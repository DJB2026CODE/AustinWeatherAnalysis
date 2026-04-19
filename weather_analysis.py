# Importing of libraries for analysis and modelling
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Austin weather dataset loaded from CSV FILE
df = pd.read_csv('austin_weather.csv')

# Data and average temperature filtered as relevant column
df = df[['Date', 'TempAvgF']]

# Conversion of data column from string to datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Extraction of year and month from date column
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month

#Select appropriate year for data (2014 for analysis - 2013 insufficient)
first_year = 2014
print(first_year)

# Filter data so that only data from 2014 remains
df_year1 = df[df['Year'] == first_year].copy()

# Sort chronologically by date
df_year1 = df_year1.sort_values(by='Date')

# Create Day of Year column (1-365)
df_year1['DayOfYear'] = df_year1['Date'].dt.dayofyear

# Calculation of 25 day moving average of temp values
df_year1['MovingAvg25'] = df_year1['TempAvgF'].rolling(window=25).mean()

# Additional innovation - 7 day moving average
df_year1['MovingAvg7'] = df_year1['TempAvgF'].rolling(window=7).mean()

# Plot showing raw temp and moving average
plt.figure(figsize=(12,6))

# Plot raw daily temp values
plt.plot(df_year1['DayOfYear'],
         df_year1['TempAvgF'],
         label='Raw Temperature',
         alpha=0.6)

# Plot of 25 day moving average
plt.plot(df_year1['DayOfYear'],
         df_year1['MovingAvg25'],
         label='25-Day Moving Average',
         linewidth=3)

# Plot of 7 day moving average (innovation)
plt.plot(df_year1['DayOfYear'],
         df_year1['MovingAvg7'],
         label='7-Day Moving Average',
         linewidth=2,
         linestyle='--')

# Label axes and title, legend etc
plt.xlabel("Day of Year")
plt.ylabel("Average Temperature (F)")
plt.title("Austin Temperature with Moving Average")

# Add gridline to interpret values clearly and tighter layout - INNOVATION
plt.grid(True, linestyle='--',alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig("moving_average_plot.png")
plt.show()

# Data for linear regression model
X = df_year1[['DayOfYear']]
y = df_year1['TempAvgF']

# Creation of linear regression model
model = LinearRegression()

# Calculate best fit for line using least squares method
model.fit(X, y)

# Print parameters of regression model
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

# Prediction of temperature values across trendline for 1st day, middle day and last day
days = pd.DataFrame({'DayOfYear': [1, 183, 365]})
trend_values = model.predict(days)
print("Trendline Values")
print("Day 1:", trend_values[0])
print("Day 183:", trend_values[1])
print("Day 365:", trend_values[2])

# Create the plot for showing regression model
plt.figure(figsize=(12,6))

# Create the scatter plot of raw temp
plt.scatter(df_year1['DayOfYear'],
            df_year1['TempAvgF'],
            alpha=0.4,
            label="Raw Data")

# Regression trendline plot
plt.plot(df_year1['DayOfYear'],
         model.predict(X),
         color='red',
         linewidth=3,
         label="Linear Regression Trendline")

# Labels, title and legend, plot
plt.xlabel("Day of Year")
plt.ylabel("Average Temperature (F)")
plt.title("Linear Regression Trendline")
plt.legend()
plt.savefig("regression_plot.png")
plt.show()
