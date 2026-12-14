import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dopasuj nazwy swoich plików wejściowych (.xlsx lub .csv)
ZBIORY = {
    "Nether": r"C:/Users/Krzysiek/Downloads/dane_nether.xlsx",
    "Overworld": r"C:/Users/Krzysiek/Downloads/dane_overworld.xlsx",
}


def analizuj_wymiar(nazwa_wymiaru: str, sciezka: str):
    if not os.path.exists(sciezka):
        print(f"[POMINIĘTO] Brak pliku: {sciezka}")
        return

    df = pd.read_csv(sciezka) if sciezka.endswith(".csv") else pd.read_excel(sciezka)
    succ = df[df["status"] == "SUCCESS"].copy()
    succ["y"] = (succ["time_sec"] / (succ["end_x"] - succ["start_x"])) * 16.0

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Nasza metoda: mediana po biomie (5-Fold CV)
    pred_mediana = np.zeros(len(succ))
    for tr, va in kf.split(succ):
        med = succ.iloc[tr].groupby("biome")["y"].median()
        pred_mediana[va] = succ.iloc[va]["biome"].map(med).fillna(succ.iloc[tr]["y"].median())

    # 2. Random Forest: tylko biom vs biom + teren 3D
    X_biom = pd.get_dummies(succ[["biome"]])
    X_full = pd.get_dummies(succ[["biome", "elevation_gain", "elevation_loss", "z_deviation_max", "water_ticks"]])

    pred_rf_biom = cross_val_predict(RandomForestRegressor(200, random_state=42), X_biom, succ["y"], cv=kf)
    pred_rf_full = cross_val_predict(RandomForestRegressor(200, random_state=42), X_full, succ["y"], cv=kf)

    modele = [
        ("Nasza mediana (biom)", pred_mediana),
        ("RF (tylko biom)", pred_rf_biom),
        ("RF (biom + teren 3D)", pred_rf_full),
    ]

    print(f"\n=== WYNIKI: {nazwa_wymiaru.upper()} (N={len(succ)}) ===")
    for nazwa, pred in modele:
        print(f"{nazwa:22s} | MAE: {mean_absolute_error(succ['y'], pred):.3f} | "
              f"RMSE: {root_mean_squared_error(succ['y'], pred):.3f} | R2: {r2_score(succ['y'], pred):.3f}")

    # 3. Wykres porównania R2 + Top 10 ważności cech
    rf = RandomForestRegressor(200, random_state=42).fit(X_full, succ["y"])
    imp = pd.Series(rf.feature_importances_, index=X_full.columns).nlargest(10).sort_values()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    ax1.bar(["Mediana\n(nasza)", "RF\n(biom)", "RF\n(biom+3D)"],
            [r2_score(succ["y"], p) for _, p in modele], color=["#94a3b8", "#60a5fa", "#10b981"])
    ax1.set_title(f"Wyjaśniona wariancja R² — {nazwa_wymiaru}")
    ax1.set_ylim(0, 1)

    imp.plot(kind="barh", ax=ax2, color="#0d9488", title=f"Top 10 ważności cech — {nazwa_wymiaru}")
    plt.tight_layout()

    out_png = os.path.join(BASE_DIR, f"porownanie_{nazwa_wymiaru.lower()}.png")
    plt.savefig(out_png)
    plt.close()
    print(f"Zapisano wykres: {out_png}")


if __name__ == "__main__":
    for wymiar, plik in ZBIORY.items():
        analizuj_wymiar(wymiar, plik)
