package com.example.wear.Prediction;

import android.content.Context;
import android.content.Intent;
import android.content.res.AssetFileDescriptor;
import android.util.Log;
import android.os.SystemClock;

import androidx.localbroadcastmanager.content.LocalBroadcastManager;

import com.example.wear.MainActivity;
import com.example.wear.NatsManager;
import com.example.wear.config.SmartFallConfig;
import com.google.gson.Gson;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Random;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.lang.NumberFormatException;

import com.example.wear.Database.Couchbase;
import com.example.wear.config.ModelConfig;
import io.nats.client.Message;
import io.nats.client.Connection;


public class PersonalizedPredictionLSTM {

    private static final String TAG = "PersonalizedPredictionLSTM";
    private static float[] MODEL_WEIGHTS = {1.0f};
    private static float[] MODEL_THRESHOLDS = {0.70f};

    public static Context con;

    // -----------------------------
    // Throttling (avoid over-requesting)
    // -----------------------------
    private static final long MIN_REQUEST_GAP_MS = 20; // set 10-20ms (e.g., 10, 15, 20)
    private static volatile long lastRequestElapsedMs = 0L;


    public static void initialize(Context context) throws IOException {
        con = context;
    }

    public static float makeInference(float[][] samples) throws Exception {
        float inference = 0.0f;
    
        if (samples == null || samples.length == 0) {
            Log.e(TAG, "samples is null or empty");
            return 0.0f;
        }
    
        if (!"Activated".equals(MainActivity.watchStatus)) {
            return 0.0f;
        }
    
        long nowElapsed = SystemClock.elapsedRealtime();
        if (MIN_REQUEST_GAP_MS > 0 && (nowElapsed - lastRequestElapsedMs) < MIN_REQUEST_GAP_MS) {
            return 0.0f;
        }
    
        ModelConfig config = ModelConfig.getModelConfig(con);
        String uuid = (config != null) ? config.uuid : null;
    
        if (uuid == null || uuid.isEmpty()) {
            Log.e(TAG, "UUID missing in ModelConfig");
            return 0.0f;
        }
    
        float[][] acc128x3 = sliceFirst128x3(samples);
        float fsHz = 30.0f;
    
        if (isLowMovement(acc128x3)) {
            return SmartFallConfig.LOW_MOVEMENT_SCORE;
        }
    
        byte[] data = InferenceBinary.encode(
                uuid,
                System.currentTimeMillis(),
                fsHz,
                acc128x3
        );
    
        inference = sendNatsRequest(uuid, data);
        lastRequestElapsedMs = nowElapsed;
    
        return inference;
    }
    
    public static float makeInferenceBatch(float[][][] accBatch) throws Exception {
        float inference = 0.0f;
    
        if (accBatch == null || accBatch.length == 0) {
            Log.e(TAG, "accBatch is null or empty");
            return 0.0f;
        }
    
        if (!"Activated".equals(MainActivity.watchStatus)) {
            return 0.0f;
        }
    
        int W = Math.min(accBatch.length, SmartFallConfig.NATS_BATCH_WINDOW_COUNT);
    
        if (W > 16) {
            Log.e(TAG, "Batch window count > 16 not supported: " + W);
            return 0.0f;
        }
    
        long nowElapsed = SystemClock.elapsedRealtime();
        if (MIN_REQUEST_GAP_MS > 0 && (nowElapsed - lastRequestElapsedMs) < MIN_REQUEST_GAP_MS) {
            return 0.0f;
        }
    
        ModelConfig config = ModelConfig.getModelConfig(con);
        String uuid = (config != null) ? config.uuid : null;
    
        if (uuid == null || uuid.isEmpty()) {
            Log.e(TAG, "UUID missing in ModelConfig");
            return 0.0f;
        }
    
        float[][][] accSend = new float[W][128][3];
        float fsHz = 30.0f;
        int lowMoveMask = 0;
    
        for (int w = 0; w < W; w++) {
            accSend[w] = sliceFirst128x3(accBatch[w]);
    
            if (isLowMovement(accSend[w])) {
                lowMoveMask |= (1 << w);
            }
        }
    
        // If all windows are low movement, avoid NATS call.
        int allMask = (1 << W) - 1;
        if ((lowMoveMask & allMask) == allMask) {
            return SmartFallConfig.LOW_MOVEMENT_SCORE;
        }
    
        byte[] data = InferenceBinary.encodeBatch(
                uuid,
                System.currentTimeMillis(),
                fsHz,
                accSend,
                W,
                lowMoveMask
        );
    
        inference = sendNatsRequest(uuid, data);
        lastRequestElapsedMs = nowElapsed;
    
        return inference;
    }
    
    private static float sendNatsRequest(String uuid, byte[] data) {
        float inference = 0.0f;
        String subject = "m." + uuid;
    
        try {
            long tStart = SystemClock.elapsedRealtime();
    
            Connection c = NatsManager.getConnectionOrNull();
            if (c == null && !NatsManager.awaitConnected(1500)) {
                Log.v(TAG, "NATS connection is null. Skipping cycle.");
                return 0.0f;
            }
    
            c = NatsManager.getConnectionOrNull();
            if (c == null) {
                Log.v(TAG, "NATS connection still null. Skipping cycle.");
                return 0.0f;
            }
    
            CompletableFuture<Message> future = c.request(subject, data);
            Message m = future.get(1, TimeUnit.SECONDS);
    
            String resp = new String(m.getData()).trim();
            inference = Float.parseFloat(resp);
    
            long tEnd = SystemClock.elapsedRealtime();
            Log.d(TAG, "Score: " + inference + " | NATS request duration: " + (tEnd - tStart) + " ms");
    
        } catch (NumberFormatException nfe) {
            Log.e(TAG, "Bad score payload: " + nfe.getMessage());
            inference = 0.0f;
        } catch (TimeoutException e) {
            Log.e(TAG, "NATS response timeout: " + e.getMessage());
            inference = 0.0f;
        } catch (CancellationException e) {
            Log.e(TAG, "NATS request cancelled/no responders: " + e.getMessage());
            inference = 0.0f;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            inference = 0.0f;
        } catch (ExecutionException e) {
            Log.e(TAG, "NATS execution exception: " + e.getMessage());
            inference = 0.0f;
        }
    
        return inference;
    }
    
    private static boolean isLowMovement(float[][] acc128x3) {
        final float ACC_THRESH = 20.0f;
    
        for (int t = 0; t < 128; t++) {
            float x = acc128x3[t][0];
            float y = acc128x3[t][1];
            float z = acc128x3[t][2];
    
            float mag = (float) Math.sqrt(x * x + y * y + z * z);
            if (mag > ACC_THRESH) {
                return false;
            }
        }
    
        return true;
    }
    
    

    public static float getThreshold() {
        return MODEL_THRESHOLDS[0];
    }

    /**
     * This method serializes the ModelConfig object and writes the result to SmartWatchValues.json
     * @param context
     */
    public static void updateConfigFile(Context context){
        ModelConfig config = ModelConfig.getModelConfig(context);
        String filename =  "SmartWatchValues.json" ;

        Gson gson = new Gson();
        String jsonString = gson.toJson(config);

        Intent modelIntent = new Intent("modelInfo");
        modelIntent.putExtra("data", jsonString);
        LocalBroadcastManager.getInstance(context).sendBroadcast(modelIntent);

        try (FileOutputStream fos = context.openFileOutput(filename, Context.MODE_PRIVATE)) {
            fos.write(jsonString.getBytes());
        }
        catch (Exception e){
            e.printStackTrace();
        }
    }

    // -----------------------------------------------------------------------
    // Utility: ensure we send exactly 128 samples x 3 axes
    // - if >128: take first 128 (keeps existing behavior style)
    // - if <128: zero-pad
    // -----------------------------------------------------------------------
    private static float[][] sliceFirst128x3(float[][] in) {
        int TARGET = 128;
        float[][] out = new float[TARGET][3];
    
        int T = (in == null) ? 0 : in.length;
        int copyT = Math.min(T, TARGET);
    
        for (int i = 0; i < copyT; i++) {
            if (in[i] == null || in[i].length < 3) continue;
            
            // Defensive: if input has >3 dims, keep first 3
            out[i][0] = in[i][0];
            out[i][1] = in[i][1];
            out[i][2] = in[i][2];
        }
        // remaining rows default to 0.0f
        return out;
    }
}
