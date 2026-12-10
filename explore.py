from bike_data import make_station_hours

df = make_station_hours()
print(df.shape)
print(df.head())
print(df["runs_empty"].value_counts())
print(df["runs_empty"].mean())
print(df.describe())
