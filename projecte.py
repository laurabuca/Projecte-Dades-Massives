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




import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# CARREGAR DATASET NET
# ==============================

df = pd.read_csv("airbnb_clean.csv")

print("Shape dataset:", df.shape)
print(df.head())


# ==============================
# Barris més cars i més barats
# ==============================

mean_price_neigh = (
    df.groupby("neighbourhood")["price"]
    .mean()
    .sort_values(ascending=False)
)

top_expensive = mean_price_neigh.head(10)
top_cheapest = mean_price_neigh.tail(10).sort_values()

print("\nTOP 10 barris més cars:")
print(top_expensive)

print("\nTOP 10 barris més barats:")
print(top_cheapest)

most_expensive = mean_price_neigh.idxmax()
cheapest = mean_price_neigh.idxmin()

print("\nBarri més car:", most_expensive)
print("Barri més barat:", cheapest)

diff = mean_price_neigh.max() - mean_price_neigh.min()
print("Diferència preu barri més car vs més barat:", round(diff,2))


plt.figure(figsize=(8,5))
top_expensive.sort_values().plot(kind="barh")
plt.title("Top 10 barris més cars")
plt.xlabel("Preu mitjà")
plt.show()

plt.figure(figsize=(8,5))
top_cheapest.plot(kind="barh", color="green")
plt.title("Top 10 barris més barats")
plt.xlabel("Preu mitjà")
plt.show()


# ==============================
# Tipus de vivenda més cara
# ==============================

mean_price_room = (
    df.groupby("room_type")["price"]
    .mean()
    .sort_values(ascending=False)
)

print("\nPreu mitjà per tipus de vivenda:")
print(mean_price_room)

most_expensive_room = mean_price_room.idxmax()
print("\nTipus de vivenda més car:", most_expensive_room)


plt.figure(figsize=(6,5))
sns.boxplot(x="room_type", y="price", data=df)
plt.title("Distribució del preu per tipus de vivenda")
plt.show()


# ==============================
# Preu mitjà per zona gran
# ==============================

plt.figure(figsize=(6,5))
df.groupby("neighbourhood_group")["price"].mean().sort_values().plot(kind="bar")
plt.title("Preu mitjà per zona")
plt.ylabel("Preu")
plt.show()


# ==============================
# Heatmap de correlacions
# ==============================

numeric_df = df.select_dtypes(include="number")

corr = numeric_df.corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Mapa de calor correlacions")
plt.show()


# ==============================
# Relació reviews i preu segons zona
# ==============================

plt.figure(figsize=(8,6))
sns.scatterplot(
    x="number_of_reviews",
    y="price",
    hue="neighbourhood_group",
    data=df,
    alpha=0.5
)
plt.title("Relació entre reviews i preu segons zona")
plt.show()


# ==============================
# Relació disponibilitat anual i preu segons zona
# ==============================

plt.figure(figsize=(8,6))
sns.scatterplot(
    x="availability_365",
    y="price",
    hue="neighbourhood_group",
    data=df,
    alpha=0.5
)
plt.title("Relació entre disponibilitat anual i preu segons zona")
plt.show()
