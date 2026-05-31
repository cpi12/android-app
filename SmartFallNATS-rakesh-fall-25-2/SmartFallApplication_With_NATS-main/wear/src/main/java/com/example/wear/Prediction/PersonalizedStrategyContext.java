package com.example.wear.Prediction;

import android.content.Context;

import java.io.IOException;

import com.example.wear.config.SmartFallConfig;

public class PersonalizedStrategyContext {

    /**
     * This method initializes the respective strategy configuration based on SmartFallConfig.MODEL_TYPE
     * @param context
     * @throws IOException
     */
    public static void initialize(Context context) throws IOException {
        switch(SmartFallConfig.PERSONALIZED_STRATEGY) {
            case  "LSTM" :
                PersonalizedPredictionLSTM.initialize(context);
                break;
            case "ENSEMBLE" :
                PersonalizedPredictionEnsemble.initialize(context);
                break;

        }
    }

    /**
     * This method calls the respective makeInference method based on the strategy provided.
     * @param samples
     * @return calculated float value
     * @throws Exception
     */
    public static float makeInference(float[][] samples) throws Exception{

        switch(SmartFallConfig.PERSONALIZED_STRATEGY) {
            case  "LSTM" :
                return PersonalizedPredictionLSTM.makeInference(samples);
            case "ENSEMBLE" :
                return PersonalizedPredictionEnsemble.makeInference(samples);

        }

        return 0;

    }

    public static float getThreshold(){

        switch(SmartFallConfig.PERSONALIZED_STRATEGY) {
            case "LSTM" :
                return PersonalizedPredictionLSTM.getThreshold();
            case "DEFAULT" :
                return PersonalizedPredictionEnsemble.getThreshold();
        }

        return 0;

    }
}
