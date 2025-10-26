import sys
import pandas as pd

if len(sys.argv) < 2:
    print("Please provide a dataset URL or path.")
    sys.exit(1)

data_path = sys.argv[1]

# The UCI dataset does not include headers, so we’ll add them manually according to the dataset documentation.
columns = [
    "age", "workclass", "fnlwgt", "education", "education-num", 
    "marital-status", "occupation", "relationship", "race", "sex", 
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

df = pd.read_csv(data_path, header=None, names=columns, na_values=" ?", skipinitialspace=True)
df.to_csv("data_raw.csv", index=False)
print("Data successfully loaded and saved as data_raw.csv")
