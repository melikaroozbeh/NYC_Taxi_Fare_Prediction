# NYC Taxi Fare Prediction

A Deep Learning project focused on exploratory data analysis and taxi fare prediction using a Deep Feedforward Neural Network (MLP) and historical New York City taxi trip data.

## Project Overview

This project implements an end-to-end regression workflow to predict NYC taxi fares using trip-related information.

The workflow includes:

- Data sampling and inspection
- Data cleaning and validation
- Exploratory Data Analysis (EDA)
- Geographic filtering
- Trip distance calculation
- Temporal feature engineering
- Chronological train, validation, and test splitting
- Feature scaling
- Linear Regression baseline
- Deep Feedforward Neural Network experiments
- Model selection and final evaluation
- Prediction error analysis

A Linear Regression model is used as a baseline. Four MLP architectures are trained and compared using validation performance. The final model is selected based on the lowest validation MAE, while the test set is reserved for final evaluation.

## Dataset

The project uses the NYC Taxi Fare Prediction dataset.

The original training data is processed in chunks to reduce memory usage:

- Chunk size: 250,000 records
- Sampling fraction per chunk: 10%
- Final random sample: 500,000 records
- Random state: 42

The dataset contains the following information:

- Fare amount
- Pickup datetime
- Pickup coordinates
- Dropoff coordinates
- Passenger count

The original training dataset is not included in this repository because of its large file size.

## Data Cleaning

The initial cleaning process includes:

- Identifying common missing-value representations.
- Converting numerical columns to appropriate data types.
- Parsing pickup timestamps.
- Converting timestamps to the `America/New_York` timezone.
- Removing missing and non-finite essential values.
- Removing non-positive fare amounts.
- Removing invalid passenger counts (outside 1–6).
- Removing globally invalid geographic coordinates.
- Removing records with zero-valued coordinates.

Duplicate records are inspected but are not automatically removed.

### Data Cleaning Results

| Cleaning Stage | Records |
|---|---:|
| Initial random sample | 500,000 |
| Removed invalid or missing records | 1,753 |
| After invalid-value removal | 498,247 |
| Removed zero-coordinate records | 9,824 |
| Final initial-cleaning dataset | 488,423 |

An additional geographic filter is applied to retain trips within the selected NYC bounding box.

| Geographic Filtering | Records |
|---|---:|
| Before geographic filtering | 488,423 |
| Outside selected bounds | 530 |
| Final dataset | 487,893 |

The selected bounding box uses longitude values from -75 to -72 and latitude values from 40 to 42. It is an approximate geographic filter rather than an exact municipal boundary.

## Exploratory Data Analysis

EDA is performed to investigate fare distributions, trip characteristics, and temporal and geographic patterns.

The analysis includes:

- Fare amount distribution and boxplots
- Passenger count distribution
- Descriptive statistics
- Fare range distribution
- Feature correlation analysis
- Passenger count versus fare amount
- Pickup and dropoff geographic distributions
- Trip distance versus fare amount
- Average fare by pickup hour
- Monthly median fare trends
- Monthly trip counts

The notebook also investigates unusually high fares and long-distance trips. These observations are flagged for analysis rather than automatically removed.

Visualizations and exported analysis reports are available in the `output/` directory.

## Feature Engineering

### Trip Distance

Trip distance is calculated using the Haversine formula, which estimates the great-circle distance between pickup and dropoff coordinates.

The resulting `distance_km` feature represents straight-line distance rather than actual road distance.

### Temporal Features

Pickup timestamps are converted to New York local time, and the following attributes are extracted:

- Pickup hour
- Day of the week
- Month

Cyclical encoding is then applied using sine and cosine transformations:

- `hour_sin`, `hour_cos`
- `day_sin`, `day_cos`
- `month_sin`, `month_cos`

This representation preserves the cyclical relationships between time values, such as the relationship between 11 PM and midnight.

### Airport Distance Analysis

Distances from pickup and dropoff locations to JFK, LaGuardia, and Newark airports are calculated.

These features are reserved for post-hoc prediction error analysis and are not included in the final model inputs.

## Model Development

### Chronological Data Split

The cleaned dataset is sorted by pickup datetime and divided chronologically:

| Dataset | Proportion | Records |
|---|---:|---:|
| Training | 70% | 341,525 |
| Validation | 15% | 73,184 |
| Test | 15% | 73,184 |

This approach evaluates the model on more recent trips while avoiding random mixing of earlier and later observations.

### Feature Scaling

`RobustScaler` is used to scale the input features.

The scaler is fitted only on the training data and then applied to validation and test data to prevent data leakage.

### Linear Regression Baseline

A Linear Regression model is trained as a baseline.

Validation performance:

| Metric | Result |
|---|---:|
| MAE | $2.9352 |
| RMSE | $6.1837 |

### Deep Feedforward Neural Network (MLP)

Four MLP architectures are trained and compared.

The network uses:

- Fully connected Dense layers
- ReLU activation functions in hidden layers
- Dropout regularization
- L2 kernel regularization
- Adam optimizer
- Mean Squared Error (MSE) loss
- Early stopping based on validation loss

Training configuration:

- Maximum epochs: 100
- Batch size: 256
- Early stopping patience: 10
- Learning rate: architecture-dependent

The final model is selected using the lowest validation MAE.

### Selected Model Architecture

The selected architecture, MLP Model 1, consists of:

| Layer | Units | Activation |
|---|---:|---|
| Input | 12 | — |
| Dense 1 | 256 | ReLU |
| Dropout | 0.20 | — |
| Dense 2 | 128 | ReLU |
| Dropout | 0.20 | — |
| Dense 3 | 64 | ReLU |
| Dense 4 | 32 | ReLU |
| Output | 1 | Linear |

Additional configuration:

- L2 regularization: 0.001
- Learning rate: 0.001
- Optimizer: Adam
- Loss function: Mean Squared Error
- Best epoch: 18

## Model Evaluation

The selected MLP is evaluated once on the held-out chronological test set.

### Final Test Results

| Metric | Test Result |
|---|---:|
| MAE | $2.6030 |
| RMSE | $5.1114 |
| MSE | 26.1269 |

The final MLP achieves lower validation MAE and RMSE than the Linear Regression baseline.

### Prediction Error Analysis

Additional evaluation includes:

- Actual versus predicted fare comparison
- Residual analysis
- Underestimation and overestimation counts
- Prediction accuracy within