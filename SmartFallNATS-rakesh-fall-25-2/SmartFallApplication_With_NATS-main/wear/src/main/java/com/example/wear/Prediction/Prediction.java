package com.example.wear.Prediction;

import android.content.Context;
import android.util.Log;

import com.couchbase.lite.Document;
import com.couchbase.lite.MutableDocument;

import org.json.JSONObject;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.sql.Timestamp;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ThreadLocalRandom;

import com.example.wear.Database.Couchbase;
import com.example.wear.Database.Database;
import com.example.wear.config.ModelConfig;
import com.example.wear.config.SmartFallConfig;
import com.example.wear.util.Event;

public class Prediction {

    private static final String TAG = "Prediction";

    public static int num_pred = 0;

    /**
     * Queue of beta windows.
     * Each beta window contains BETA_LIMIT Event samples.
     */
    private static ConcurrentLinkedQueue<ConcurrentLinkedQueue<Event>> alphaQueue;

    /**
     * Sliding sensor sample queue.
     */
    private static ConcurrentLinkedQueue<Event> betaQueue;

    /**
     * Used only in single-window mode.
     * Stores one server score per beta window.
     */
    private static ConcurrentLinkedQueue<Float> heuristicsQueue;

    private static int ALPHA_LIMIT;
    private static int BETA_LIMIT;
    private static int STEP_SIZE;

    private static float THRESHOLD = 0.5f;
    private static boolean threshHoldExceeded = false;

    private static ArrayList<float[]> trueNegativeData;
    private static ArrayList<Timestamp> trueNegativeTimestamps;

    private static ArrayList<float[]> exceededData;
    private static ArrayList<Timestamp> exceededTimestamps;

    private static JSONObject tracker;
    private static Context cContext;

    public static void initialize(Context context) throws IOException {
        cContext = context;

        PredictionContext.initializeModel(context);

        alphaQueue = new ConcurrentLinkedQueue<>();
        betaQueue = new ConcurrentLinkedQueue<>();
        heuristicsQueue = new ConcurrentLinkedQueue<>();

        trueNegativeData = new ArrayList<>();
        trueNegativeTimestamps = new ArrayList<>();
        exceededData = new ArrayList<>();
        exceededTimestamps = new ArrayList<>();

        THRESHOLD = PredictionContext.getThreshold();
        ALPHA_LIMIT = SmartFallConfig.ALPHA_LIMIT;
        BETA_LIMIT = SmartFallConfig.BETA_LIMIT;
        STEP_SIZE = SmartFallConfig.STEP_SIZE;

        Log.d(TAG, "Threshold: " + THRESHOLD);
        Log.d(TAG, "USE_BATCH_NATS: " + SmartFallConfig.USE_BATCH_NATS);
    }

    /**
     * Main prediction entry point.
     *
     * USE_BATCH_NATS = false:
     *   - Sends one beta window at a time.
     *   - Stores each score in heuristicsQueue.
     *   - Averages ALPHA_LIMIT scores.
     *
     * USE_BATCH_NATS = true:
     *   - Collects ALPHA_LIMIT beta windows.
     *   - Sends all windows together in one NATS request.
     *   - Server returns one averaged score.
     */
    public static void makePrediction(Event event) throws Exception {

        if (event == null) {
            return;
        }

        if (betaQueue.size() >= BETA_LIMIT) {

            // Important:
            // Store a snapshot of betaQueue, not the live betaQueue reference.
            alphaQueue.offer(new ConcurrentLinkedQueue<>(betaQueue));

            if (SmartFallConfig.USE_BATCH_NATS) {
                runBatchModeDecision();
            } else {
                runSingleModeDecision();
            }

            // Slide beta window by one sample.
            betaQueue.poll();
        }

        betaQueue.offer(event);
    }

    /**
     * Single-window mode.
     * Sends the latest beta window to the server and stores the returned score.
     * Once ALPHA_LIMIT scores are available, average them and apply decision logic.
     */
    private static void runSingleModeDecision() throws Exception {

        if (alphaQueue.isEmpty()) {
            return;
        }

        Object[] alphaArr = alphaQueue.toArray();

        @SuppressWarnings("unchecked")
        ConcurrentLinkedQueue<Event> latestWindow =
                (ConcurrentLinkedQueue<Event>) alphaArr[alphaArr.length - 1];

        float[][] betaSamples = queueToAccWindow(latestWindow);

        float score = PredictionContext.makeInference(betaSamples);
        heuristicsQueue.offer(score);

        if (alphaQueue.size() >= ALPHA_LIMIT && heuristicsQueue.size() >= ALPHA_LIMIT) {
            float output = averageHeuristics();
            applyDecision(output);
            num_pred++;
        }
    }

    /**
     * Batch mode.
     * Sends the latest ALPHA_LIMIT beta windows together in one NATS request.
     */
    private static void runBatchModeDecision() throws Exception {

        if (alphaQueue.size() < ALPHA_LIMIT) {
            return;
        }

        float[][][] accBatch = buildAccBatchFromAlpha();

        float output = PredictionContext.makeInferenceBatch(accBatch);

        applyDecision(output);
        num_pred++;
    }

    private static float averageHeuristics() {
        float sum = 0.0f;
        int count = 0;

        ConcurrentLinkedQueue<Float> tempQueue = new ConcurrentLinkedQueue<>(heuristicsQueue);

        while (!tempQueue.isEmpty()) {
            Float v = tempQueue.poll();
            if (v != null) {
                sum += v;
                count++;
            }
        }

        if (count == 0) {
            return 0.0f;
        }

        return sum / count;
    }

    /**
     * Build a batch using the latest W alpha windows.
     * Each window is accel-only: [128][3].
     */
    private static float[][][] buildAccBatchFromAlpha() {

        int configuredW = SmartFallConfig.NATS_BATCH_WINDOW_COUNT;
        int W = Math.min(ALPHA_LIMIT, configuredW);

        // Binary v2 mask supports up to 16 windows.
        W = Math.min(W, 16);

        float[][][] accBatch = new float[W][BETA_LIMIT][3];

        Object[] alphaArr = alphaQueue.toArray();
        int start = Math.max(0, alphaArr.length - W);

        for (int w = 0; w < W; w++) {
            @SuppressWarnings("unchecked")
            ConcurrentLinkedQueue<Event> q =
                    (ConcurrentLinkedQueue<Event>) alphaArr[start + w];

            float[][] window = queueToAccWindow(q);

            for (int t = 0; t < BETA_LIMIT && t < window.length; t++) {
                accBatch[w][t][0] = window[t][0];
                accBatch[w][t][1] = window[t][1];
                accBatch[w][t][2] = window[t][2];
            }
        }

        return accBatch;
    }

    /**
     * Converts a beta queue into [BETA_LIMIT][3].
     * If Event.getData() has 6 values, only ax, ay, az are used.
     */
    private static float[][] queueToAccWindow(ConcurrentLinkedQueue<Event> q) {

        float[][] out = new float[BETA_LIMIT][3];

        if (q == null) {
            return out;
        }

        ConcurrentLinkedQueue<Event> tempQueue = new ConcurrentLinkedQueue<>(q);

        for (int t = 0; t < BETA_LIMIT; t++) {
            Event ev = tempQueue.poll();

            if (ev == null) {
                break;
            }

            float[] d = ev.getData();

            if (d == null || d.length < 3) {
                continue;
            }

            out[t][0] = d[0];
            out[t][1] = d[1];
            out[t][2] = d[2];
        }

        return out;
    }

    /**
     * Shared decision logic for both single-window and batch modes.
     */
    private static void applyDecision(float output) throws Exception {

        Log.d(TAG, "Final output: " + output + " | Threshold: " + THRESHOLD);

        if (output < THRESHOLD) {

            threshHoldExceeded = false;

            if (trueNegativeData.size() > 375) {
                MutableDocument doc = createTestDocument(
                        trueNegativeData,
                        trueNegativeTimestamps,
                        "TN"
                );

                if (doc != null) {
                    Database.insertDocument(doc);
                }

                trueNegativeData.clear();
                trueNegativeTimestamps.clear();
            }

            // Slide alpha by STEP_SIZE windows.
            for (int i = 0; i < STEP_SIZE; i++) {
                if (alphaQueue.isEmpty()) {
                    break;
                }

                ConcurrentLinkedQueue<Event> firstWindow = alphaQueue.peek();

                if (firstWindow == null || firstWindow.peek() == null) {
                    alphaQueue.poll();

                    if (!SmartFallConfig.USE_BATCH_NATS) {
                        heuristicsQueue.poll();
                    }

                    continue;
                }

                Event ev = firstWindow.peek();
                trueNegativeData.add(ev.getData());
                trueNegativeTimestamps.add(ev.getTimestamp());

                alphaQueue.poll();

                if (!SmartFallConfig.USE_BATCH_NATS) {
                    heuristicsQueue.poll();
                }
            }

        } else if (output >= THRESHOLD && !threshHoldExceeded) {

            threshHoldExceeded = true;

            while (!alphaQueue.isEmpty()) {

                if (alphaQueue.size() == 1) {
                    ConcurrentLinkedQueue<Event> tempBetaQueue = alphaQueue.poll();

                    while (tempBetaQueue != null && !tempBetaQueue.isEmpty()) {
                        Event ev = tempBetaQueue.poll();

                        if (ev == null) {
                            continue;
                        }

                        exceededData.add(ev.getData());
                        exceededTimestamps.add(ev.getTimestamp());
                    }

                } else {
                    ConcurrentLinkedQueue<Event> firstWindow = alphaQueue.peek();

                    if (firstWindow == null || firstWindow.peek() == null) {
                        alphaQueue.poll();
                        continue;
                    }

                    Event ev = firstWindow.peek();
                    exceededData.add(ev.getData());
                    exceededTimestamps.add(ev.getTimestamp());

                    alphaQueue.poll();
                }
            }

            MutableDocument doc = createTestDocument(
                    exceededData,
                    exceededTimestamps,
                    "???"
            );

            if (doc != null) {
                Database.insertDocument(doc);
            }

            exceededData.clear();
            exceededTimestamps.clear();
            reset();

        } else {

            // output >= THRESHOLD but threshold was already exceeded.
            // Drain current queue into TN buffer and clear heuristic scores.
            threshHoldExceeded = false;

            while (!alphaQueue.isEmpty()) {
                ConcurrentLinkedQueue<Event> firstWindow = alphaQueue.peek();

                if (firstWindow == null || firstWindow.peek() == null) {
                    alphaQueue.poll();
                    continue;
                }

                Event ev = firstWindow.peek();
                trueNegativeData.add(ev.getData());
                trueNegativeTimestamps.add(ev.getTimestamp());

                alphaQueue.poll();
            }

            while (!heuristicsQueue.isEmpty()) {
                heuristicsQueue.poll();
            }
        }
    }

    public static void onFellClickedInWatch() throws Exception {

        Log.w(TAG, "Manual FALL button pressed on watch!");

        while (!alphaQueue.isEmpty()) {

            if (alphaQueue.size() == 1) {
                ConcurrentLinkedQueue<Event> tempBetaQueue = alphaQueue.poll();

                while (tempBetaQueue != null && !tempBetaQueue.isEmpty()) {
                    Event ev = tempBetaQueue.poll();

                    if (ev == null) {
                        continue;
                    }

                    exceededData.add(ev.getData());
                    exceededTimestamps.add(ev.getTimestamp());
                }

            } else {
                ConcurrentLinkedQueue<Event> firstWindow = alphaQueue.peek();

                if (firstWindow == null || firstWindow.peek() == null) {
                    alphaQueue.poll();
                    continue;
                }

                Event ev = firstWindow.peek();
                exceededData.add(ev.getData());
                exceededTimestamps.add(ev.getTimestamp());

                alphaQueue.poll();
            }
        }

        MutableDocument doc = createTestDocument(exceededData, exceededTimestamps, "???"); // previously TP

        if (doc != null) {
            Database.insertDocument(doc);
        }

        exceededData.clear();
        exceededTimestamps.clear();
        reset();
    }

    private static void saveData(ConcurrentLinkedQueue<Event> betaQueue) {

        ConcurrentLinkedQueue<Event> tempQueue = new ConcurrentLinkedQueue<>(betaQueue);

        File folder = new File(cContext.getFilesDir() + "/Folder");

        if (!folder.exists()) {
            boolean created = folder.mkdir();
            Log.d(TAG, "Folder created: " + created);
        }

        Date now = new Date();
        SimpleDateFormat dateFormat = new SimpleDateFormat("yyyyMMddHHmmssSSSS");
        String time = dateFormat.format(now);

        final String filename = folder.toString() + "/" + "Test" + time + ".csv";
        Log.d(TAG, "Saving window to: " + filename);

        try {
            FileWriter fw = new FileWriter(filename);

            fw.append("timestamp");
            fw.append(',');
            fw.append("Acc_x");
            fw.append(',');
            fw.append("Acc_y");
            fw.append(',');
            fw.append("Acc_z");
            fw.append(',');
            fw.append('\n');

            while (!tempQueue.isEmpty()) {
                try {
                    Event event = tempQueue.poll();

                    if (event == null) {
                        continue;
                    }

                    float[] data = event.getData();

                    if (data == null || data.length < 3) {
                        continue;
                    }

                    String timestamp = event.getTimestamp().toString();

                    fw.append(timestamp);
                    fw.append(',');
                    fw.append(String.valueOf(data[0]));
                    fw.append(',');
                    fw.append(String.valueOf(data[1]));
                    fw.append(',');
                    fw.append(String.valueOf(data[2]));
                    fw.append(',');
                    fw.append('\n');

                } catch (Exception e) {
                    Log.e(TAG, "Error writing sample: " + e.getMessage());
                }
            }

            fw.close();

        } catch (Exception e) {
            Log.e(TAG, "Error saving data: " + e.getMessage());
        }
    }

    public static void reset() {
        threshHoldExceeded = false;

        if (alphaQueue != null) {
            alphaQueue.clear();
        }

        if (betaQueue != null) {
            betaQueue.clear();
        }

        if (heuristicsQueue != null) {
            heuristicsQueue.clear();
        }
    }

    /**
     * Accel-only document creation.
     * If Event.getData() has 6 values, gyro values are ignored here.
     */
    public static MutableDocument createTestDocument(
            ArrayList<float[]> dataArray,
            ArrayList<Timestamp> timeStamps,
            String label
    ) {

        MutableDocument mutableDocument = null;

        try {
            if (dataArray == null || dataArray.isEmpty()) {
                Log.w(TAG, "createTestDocument skipped: dataArray is empty");
                return null;
            }

            if (timeStamps == null || timeStamps.isEmpty()) {
                Log.w(TAG, "createTestDocument skipped: timeStamps is empty");
                return null;
            }

            ModelConfig config = ModelConfig.getModelConfig();

            Date now = new Date();
            SimpleDateFormat dateFormat = new SimpleDateFormat("yyyyMMddHHmmssSSS");
            String time = dateFormat.format(now);

            int randomNum = ThreadLocalRandom.current().nextInt(1000, 9999);
            String id = String.format("UUID %s TIME %s RAND %s", config.uuid, time, randomNum);

            mutableDocument = new MutableDocument(id);
            mutableDocument.setString("uuid", config.uuid);

            StringBuilder watchX = new StringBuilder();
            StringBuilder watchY = new StringBuilder();
            StringBuilder watchZ = new StringBuilder();
            StringBuilder timeStampsInMilli = new StringBuilder();

            mutableDocument.setString("comparableTime", time);
            mutableDocument.setLong("firstTimestamp", System.currentTimeMillis());

            timeStampsInMilli.append(timeStamps.get(0).getTime());

            for (int i = 1; i < timeStamps.size(); i++) {
                timeStampsInMilli.append(",");
                timeStampsInMilli.append(timeStamps.get(i).getTime());
            }

            float[] first = dataArray.get(0);

            if (first != null && first.length >= 3) {
                watchX.append(first[0]);
                watchY.append(first[1]);
                watchZ.append(first[2]);
            }

            for (int i = 1; i < dataArray.size(); i++) {
                float[] data = dataArray.get(i);

                if (data != null && data.length >= 3) {
                    watchX.append(",");
                    watchY.append(",");
                    watchZ.append(",");

                    watchX.append(data[0]);
                    watchY.append(data[1]);
                    watchZ.append(data[2]);
                }
            }

            mutableDocument.setString("timestamp", timeStampsInMilli.toString());
            mutableDocument.setString("type", label);
            mutableDocument.setString("model_version", "" + ModelConfig.getModelConfig().modelVersion);

            mutableDocument.setString("watch_accelerometer_x", watchX.toString());
            mutableDocument.setString("watch_accelerometer_y", watchY.toString());
            mutableDocument.setString("watch_accelerometer_z", watchZ.toString());

            if (tracker != null) {
                tracker.put("lastDoc", id);
                tracker.put("docId", "model-version-available-on-server");

                if (tracker.getString("firstDoc").equals("null")) {
                    tracker.put("firstDoc", id);
                }

                Couchbase.updateDocument(config.trackerId + "local", tracker);
            }

        } catch (Exception e) {
            Log.e(TAG, "Exception while creating test document: " + e.getMessage());
        }

        return mutableDocument;
    }


    public static void uploadTracker(Context context){
        ModelConfig config = ModelConfig.getModelConfig(context);
        try{
            Document doc = Couchbase.fetchDocument(config.trackerId + "local");
            if(doc != null){
                MutableDocument document =new MutableDocument(config.trackerId);

                document.setString("firstDoc", doc.getString("firstDoc"));
                document.setString("lastDoc", doc.getString("lastDoc"));
                document.setString("docId", doc.getString("docId"));
                document.setString("type", "tracker");
                document.setString("uuid", doc.getString("uuid"));
                document.setString("version", doc.getString("version"));
                Couchbase.insertDocument(document);
            }

        } catch(Exception e){
            Log.e(TAG, "Exception while uploading tracker document : " + e.getMessage());
        }



    }


    public static  void updateTracker(Context context){
        ModelConfig config = ModelConfig.getModelConfig(context);
        try {

            if(config.trackerId == null){
                Date now = new Date();
                SimpleDateFormat dateFormat = new SimpleDateFormat("yyyyMMddHHmmssSSS");
                String time = dateFormat.format(now);
                String id = String.format("UUID %s TIME %s VERSION %s", config.uuid, time, config.modelVersion);
                MutableDocument document = new MutableDocument(id + "local");
                document.setString("firstDoc",null);
                document.setString("lastDoc",null);
                document.setString("docId",config.newDocID);
                document.setString("type", "trackingCurrent");
                document.setString("uuid", config.uuid);
                document.setString("version", String.valueOf(config.modelVersion));
                Couchbase.insertDocument(document);
                tracker = new JSONObject(document.toMap());
                config.trackerId = id;
                PersonalizedPredictionLSTM.updateConfigFile(context);
            }else {
                Document doc = Couchbase.fetchDocument(config.trackerId + "local");
                if(doc == null || doc.getString("docId") == null || !doc.getString("docId").equals(config.newDocID)){
                    uploadTracker(context);
                    Date now = new Date();
                    SimpleDateFormat dateFormat = new SimpleDateFormat("yyyyMMddHHmmssSSS");
                    String time = dateFormat.format(now);
                    String id = String.format("UUID %s TIME %s VERSION %s", config.uuid, time, config.modelVersion);
                    MutableDocument document = new MutableDocument(id + "local");
                    document.setString("firstDoc",null);
                    document.setString("lastDoc",null);
                    document.setString("docId",config.newDocID);
                    document.setString("type", "trackingCurrent");
                    document.setString("uuid", config.uuid);
                    document.setString("version", String.valueOf(config.modelVersion));
                    Couchbase.insertDocument(document);
                    tracker = new JSONObject(document.toMap());
                    config.trackerId = id;
                    PersonalizedPredictionLSTM.updateConfigFile(context);

                }else {
                    tracker = new JSONObject(doc.toMap());
                }
            }
        } catch (Exception e){
            e.printStackTrace();
        }

    }

}
