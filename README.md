# Temperature Forecasting using Darts Deep Learning Models

This repository contains a time series forecasting project for predicting daily mean temperature using deep learning models from the **Darts** library.

The project uses the **Daily Delhi Climate** dataset and compares several forecasting models, including **DeepAR**, **N-BEATS**, **Temporal Fusion Transformer (TFT)**, and **Temporal Convolutional Network (TCN)**.

## Project Overview

Time series forecasting is an important task in weather analysis, energy planning, and climate-related applications. In this project, daily weather data is used to predict the future values of mean temperature.

The target variable is:

```text
meantemp
```

The project evaluates different forecasting models with different covariate settings, including:

* No covariates
* Calendar-based future covariates
* Weather-based past covariates
* Combined future and past covariates

## Objectives

The main objectives of this project are:

* To perform daily temperature forecasting using deep learning models
* To compare multiple forecasting architectures
* To evaluate the effect of covariates on forecasting performance
* To use calendar-based covariates such as month and season
* To use weather-based covariates such as humidity, wind speed, and mean pressure
* To compare models using MAE and MAPE
* To visualize predicted temperature values against actual values

## Dataset

This project uses the Daily Delhi Climate dataset.

The dataset files are:

```text
DailyDelhiClimateTrain.csv
DailyDelhiClimateTest.csv
```

The main columns used in this project are:

```text
date
meantemp
humidity
wind_speed
meanpressure
```

The target variable is `meantemp`, which represents the daily mean temperature.

The weather covariates used in some models are:

```text
humidity
wind_speed
meanpressure
```

Calendar-based covariates are generated from the date column:

```text
month
season
```

## Project Workflow

The project follows these main steps:

1. Import required libraries
2. Load the training and testing datasets
3. Combine the datasets into a single time series
4. Convert the date column into a time index
5. Create a Darts `TimeSeries` object
6. Fill missing values
7. Scale the target time series
8. Split the data into training and validation sets
9. Create future covariates using month and season
10. Create past covariates using humidity, wind speed, and mean pressure
11. Train different forecasting models
12. Generate forecasts for a 10-day horizon
13. Evaluate model performance using MAE and MAPE
14. Visualize actual and predicted temperature values
15. Compare final model results

## Models Used

### 1. DeepAR

DeepAR is implemented using the Darts `RNNModel` with an LSTM architecture and Gaussian likelihood.

Two DeepAR experiments are included:

* DeepAR without covariates
* DeepAR with month and season future covariates

### 2. N-BEATS

N-BEATS is a deep learning model designed for time series forecasting.

Two N-BEATS experiments are included:

* N-BEATS without covariates
* N-BEATS with weather-based past covariates

### 3. Temporal Fusion Transformer

The Temporal Fusion Transformer is used for forecasting with covariates.

Two TFT experiments are included:

* TFT with month and season future covariates
* TFT with both future and past covariates

### 4. Temporal Convolutional Network

The TCN model is used as a convolution-based time series forecasting model.

Two TCN experiments are included:

* TCN without covariates
* TCN with weather-based past covariates

## Covariates

This project compares the effect of different covariates on forecasting performance.

### Future Covariates

Future covariates are variables that are known for future time steps.

In this project, future covariates include:

```text
month
season
```

### Past Covariates

Past covariates are variables that are only available from past observations.

In this project, past covariates include:

```text
humidity
wind_speed
meanpressure
```

## Model Comparison Based on MAE

| Model / Covariates | No Covariates | Month and Season | Humidity, Wind Speed, and Mean Pressure | Month, Season, Humidity, Wind Speed, and Mean Pressure |
| ------------------ | ------------: | ---------------: | --------------------------------------: | -----------------------------------------------------: |
| DeepAR             |        0.0979 |           0.0811 |                                     N/A |                                                    N/A |
| N-BEATS            |        0.0413 |              N/A |                                  0.0733 |                                                    N/A |
| TFT                |           N/A |           0.0425 |                                     N/A |                                                 0.0420 |
| TCN                |        0.0420 |              N/A |                                  0.0420 |                                                    N/A |

## Results Summary

The results show that the forecasting performance depends on both the model architecture and the type of covariates used.

Among the tested models, N-BEATS without covariates, TFT with combined covariates, and TCN models achieved strong MAE performance. DeepAR improved when month and season covariates were added, showing that calendar-based information can help capture seasonal temperature patterns.

The comparison also shows that adding covariates does not always guarantee better performance. The usefulness of covariates depends on the model architecture and how the model uses additional information.

## Project Structure

```text
temperature-forecasting-darts-model-comparison/
│
├── data/
│   ├── DailyDelhiClimateTrain.csv
│   └── DailyDelhiClimateTest.csv
│
├── src/
│   ├── deepar_nbeats.py
│   ├── tft_model.py
│   └── tcn_model.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## File Description

* `deepar_nbeats.py`: Implements DeepAR and N-BEATS forecasting models.
* `tft_model.py`: Implements Temporal Fusion Transformer forecasting experiments.
* `tcn_model.py`: Implements Temporal Convolutional Network forecasting experiments.
* `DailyDelhiClimateTrain.csv`: Training dataset.
* `DailyDelhiClimateTest.csv`: Testing dataset.
* `requirements.txt`: List of required Python packages.
* `README.md`: Project documentation.

## Requirements

This project requires Python 3.

Required Python packages include:

```text
numpy
pandas
matplotlib
u8darts[torch]
torch
pytorch-lightning
```

You can install the required packages using:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone or download this repository.

2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Place the dataset files inside the `data` folder:

```text
data/DailyDelhiClimateTrain.csv
data/DailyDelhiClimateTest.csv
```

4. Run each model script:

```bash
python src/deepar_nbeats.py
python src/tft_model.py
python src/tcn_model.py
```

## Forecast Horizon

All models are evaluated using a forecast horizon of:

```text
10 days
```

The models predict the next 10 days of mean temperature and compare the predictions with the validation data.

## Evaluation Metrics

The models are evaluated using:

```text
MAE
MAPE
```

MAE measures the average absolute forecasting error. Lower MAE values indicate better forecasting performance.

MAPE measures the forecasting error as a percentage. Lower MAPE values also indicate better performance.

## Visualizations

The scripts include plots comparing:

* Actual temperature values
* Predicted temperature values
* Forecast results for different models
* Forecast performance with and without covariates

These visualizations help show how closely each model follows the real temperature time series.

## Notes

Some models support only specific types of covariates.

For example:

* DeepAR is mainly evaluated with future covariates in this project.
* N-BEATS is evaluated with past covariates.
* TFT is evaluated with future covariates and with combined future and past covariates.
* TCN is evaluated with past covariates.

Because of these differences, some table entries are marked as `N/A`.

## Applications

This project can be useful for:

* Time series forecasting practice
* Weather forecasting experiments
* Learning the Darts library
* Comparing deep learning forecasting models
* Understanding the effect of covariates
* Educational and research projects in machine learning

## Author

Reza Darabpour

## License

This project is provided for educational and learning purposes.
