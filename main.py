import pandas as pd
from thefuzz import fuzz

PATH = 'data/autokz2019.csv'

df = pd.read_csv(PATH, sep=';')

print(df.head(), end='\n\n')

