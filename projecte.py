# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 17:11:31 2026

@author: laura
"""

import pandas as pd

# ==============================
# Cargar dataset
# ==============================

def load_dataset(path):
    df = pd.read_csv(path)
    print("Dataset cargado:", df.shape)
    return df


# ==============================
# Eliminar columnas irrelevantes
# ==============================

def drop_irrelevant_columns(df):

    cols_to_drop = [
        "id",
        "name",
        "host_id",
        "host_name",
        "last_review",
        "latitude",
        "longitude",
        "calculated_host_listings_count"
    ]

    df = df.drop(columns=cols_to_drop, errors="ignore")
    print("Columnas eliminadas. Shape:", df.shape)

    return df


# ==============================
# Eliminar NAN importantes
# ==============================

def remove_important_nans(df):

    important_cols = [
        "price",
        "neighbourhood",
        "room_type",
        "neighbourhood_group"
    ]

    df = df.dropna(subset=important_cols)
    print("NAN importantes eliminados. Shape:", df.shape)

    return df


# ==============================
# Rellenar NAN secundarios
# ==============================

def fill_secondary_nans(df):

    # reviews_per_month suele tener muchos NAN
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

    return df


# ==============================
# Filtrar outliers simples
# ==============================

def filter_outliers(df):

    df = df[df["price"] < 500]
    df = df[df["minimum_nights"] < 100]

    print("Outliers filtrados. Shape:", df.shape)

    return df


# ==============================
# Pipeline completo de limpieza
# ==============================

def clean_airbnb_dataset(path):

    df = load_dataset(path)
    df = drop_irrelevant_columns(df)
    df = remove_important_nans(df)
    df = fill_secondary_nans(df)
    df = filter_outliers(df)

    return df


# ==============================
# Guardar dataset limpio
# ==============================

def save_clean_dataset(df, output_path="airbnb_clean.csv"):

    df.to_csv(output_path, index=False)
    print("Dataset limpio guardado en:", output_path)



# ==============================
# MAIN
# ==============================

if __name__ == "__main__":

    path = "AB_NYC_2019.csv"   # <- cambia por tu ruta

    df_clean = clean_airbnb_dataset(path)

    print(df_clean.head())
    print(df_clean.describe())

    save_clean_dataset(df_clean)




import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# CARREGAR DATASET NET
# ==============================

df = pd.read_csv("airbnb_clean.csv")

print("Shape dataset:", df.shape)
print(df.head())


# ==============================
# PREGUNTA 1 — Barris més cars/barats
# ==============================

mean_price_neigh = (
    df.groupby("neighbourhood")["price"]
    .mean()
    .sort_values(ascending=False)
)

print("\nTOP 10 barris més cars:")
print(mean_price_neigh.head(10))

print("\nTOP 10 barris més barats:")
print(mean_price_neigh.tail(10))

diff = mean_price_neigh.max() - mean_price_neigh.min()
print("\nDiferència preu barri més car vs més barat:", round(diff,2))


plt.figure()
mean_price_neigh.head(10).sort_values().plot(kind="barh")
plt.title("Top 10 barris més cars")
plt.xlabel("Preu mitjà")
plt.show()


# ==============================
# PREGUNTA 2 — Tipus vivenda més cara
# ==============================

mean_price_room = (
    df.groupby("room_type")["price"]
    .mean()
    .sort_values(ascending=False)
)

print("\nPreu mitjà per tipus de vivenda:")
print(mean_price_room)


plt.figure()
sns.boxplot(x="room_type", y="price", data=df)
plt.title("Distribució del preu per tipus de vivenda")
plt.show()


# ==============================
# EXTRA — Preu per neighbourhood_group
# ==============================

plt.figure()
df.groupby("neighbourhood_group")["price"].mean().sort_values().plot(kind="bar")
plt.title("Preu mitjà per zona")
plt.ylabel("Preu")
plt.show()


# ==============================
# PREGUNTA 3 — Heatmap correlació
# ==============================

numeric_df = df.select_dtypes(include="number")

corr = numeric_df.corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Mapa de calor correlacions")
plt.show()


# ==============================
# Scatter reviews vs price
# ==============================

plt.figure()
sns.scatterplot(x="number_of_reviews", y="price", data=df)
plt.title("Relació entre reviews i preu")
plt.show()
