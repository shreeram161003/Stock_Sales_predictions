import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# 1. Download Stock Data
stock_symbol = "TSLA"   # You can change to TSLA, MSFT, INFY.NS, TCS.NS
data = yf.download(stock_symbol, start="2015-01-01", end="2024-01-01")
data.head()
data.info()

data.isna().sum()

closing_price = data[['Close']]

# 2. Data Preprocessing
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(closing_price)

train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

time_step = 60
X_train, y_train = create_dataset(train_data, time_step)
X_test, y_test = create_dataset(test_data, time_step)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

#3. Build LSTM Model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

 #4. Train Model
model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

# 5. Prediction
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)

actual_price = scaler.inverse_transform(closing_price.values)

# 6. Visualization

plt.figure(figsize=(12,6))
plt.plot(actual_price, label="Actual Price")

train_plot = np.empty_like(actual_price)
train_plot[:] = np.nan
train_plot[time_step:len(train_predict)+time_step] = train_predict

test_plot = np.empty_like(actual_price)
test_plot[:] = np.nan
test_plot[len(train_predict)+(time_step*2):len(actual_price)] = test_predict

plt.plot(train_plot, label="Training Prediction")
plt.plot(test_plot, label="Testing Prediction")

plt.title(f"{stock_symbol} Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()

# 7. Predict Next Day Price
# -------------------------------
last_60_days = scaled_data[-60:]
last_60_days = last_60_days.reshape(1, 60, 1)

next_day_price = model.predict(last_60_days)
next_day_price = scaler.inverse_transform(next_day_price)

print("Predicted Next Day Closing Price:", next_day_price[0][0])

# Evaluation Metrics
# -------------------------------

mse = mean_squared_error(y_test, test_predict)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, test_predict)
r2 = r2_score(y_test, test_predict)

print("Model Evaluation Metrics:")
print("MSE  :", mse)
print("RMSE :", rmse)
print("MAE  :", mae)
