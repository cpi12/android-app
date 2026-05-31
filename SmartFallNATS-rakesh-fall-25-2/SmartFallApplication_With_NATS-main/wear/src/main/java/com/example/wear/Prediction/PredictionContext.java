package com.example.wear.Prediction;

import android.content.Context;

import java.io.IOException;

import com.example.wear.config.SmartFallConfig;

public class PredictionContext {

    /**
     * This method initializes the respective strategy configuration based on SmartFallConfig.MODEL_TYPE
     * @param context
     * @throws IOException
     */

    public static void initializeModel(Context context) throws IOException {
        switch(SmartFallConfig.MODEL_TYPE) {
            case  "PERSONALIZED" :
                PersonalizedStrategyContext.initialize(context);
                break;
            case "LSTM" :
                TensorFlowLiteLSTM.initialize(context);
                break;
            case "DEFAULT" :
                TensorFlowLiteEnsemble.initialize(context);
                break;
        }
    }

    /**
     * This method calls the respective makeInference method based on the strategy provided.
     * @param samples
     * @return calculated float value
     * @throws Exception
     */
    // public static float makeInference(float[][] samples) throws Exception{

    //     switch(SmartFallConfig.MODEL_TYPE) {
    //         case  "PERSONALIZED" :
    //             return PersonalizedStrategyContext.makeInference(samples);
    //         case "LSTM" :
    //             return TensorFlowLiteLSTM.makeInference(samples);
    //         case "DEFAULT" :
    //             return TensorFlowLiteEnsemble.makeInference(samples);
    //     }

    //     return 0;

    // }

    public static float makeInference(float[][] samples) throws Exception {
        return PersonalizedPredictionLSTM.makeInference(samples);
    }
    
    public static float makeInferenceBatch(float[][][] accBatch) throws Exception {
        return PersonalizedPredictionLSTM.makeInferenceBatch(accBatch);
    }

    /**
     * This method calls the respective getThreshold method based on the strategy provided.
     * @param samples
     * @return calculated float value
     * @throws Exception
     */
    public static float getThreshold(){

        switch(SmartFallConfig.MODEL_TYPE) {
            case  "PERSONALIZED" :
                return PersonalizedStrategyContext.getThreshold();
            case "LSTM" :
                return 0.19f;
            case "DEFAULT" :
                return 0.3f;
        }

        return 0;

    }
}
