# 📊 Superstore EDA — Referans Notları
*Proje 1: Time Series Sales Forecasting*

---

## 🗂️ Dataset
| Özellik | Değer |
|---|---|
| Satır sayısı | 9.800 |
| Kolon sayısı | 18 |
| Tarih aralığı | 2015-01 → 2018-12 |
| Aylık veri | 48 ay |
| Target | `Sales` |

---

## ⚙️ Temel Kodlar

### Veriyi yükle
```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/train.csv")
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
df.drop(columns=['Postal Code'], inplace=True)
```

### Dtype'a göre filtrele
```python
df.select_dtypes(include='object').columns   # string kolonlar
df.select_dtypes(include='number').columns   # numeric kolonlar
```

### Aylık aggregate
```python
df['YearMonth'] = df['Order Date'].dt.to_period('M')
monthly_sales   = df.groupby('YearMonth')['Sales'].sum()
```

### Min / Max ay
```python
print('Kaç ay:',        len(monthly_sales))
print('Min satış:',     monthly_sales.min(), '→', monthly_sales.idxmin())
print('Max satış:',     monthly_sales.max(), '→', monthly_sales.idxmax())
```

### Kategori bazlı aylık satış
```python
category_sales = (
    df.groupby(['YearMonth', 'Category'])['Sales']
    .sum()
    .unstack('Category')
)
```

---

## 📈 Görselleştirmeler

### Line plot
```python
monthly_sales.plot(figsize=(14, 5), title='Monthly Sales 2015-2018')
plt.ylabel('Sales')
plt.tight_layout()
plt.show()
```

### STL Decomposition
```python
from statsmodels.tsa.seasonal import seasonal_decompose

monthly_sales_dt = monthly_sales.copy()
monthly_sales_dt.index = monthly_sales_dt.index.to_timestamp()

decomposition = seasonal_decompose(monthly_sales_dt, model='additive', period=12)
decomposition.plot()
plt.tight_layout()
plt.show()
```
> `period=12` → aylık veri, yıllık sezonalite

### Autocorrelation (ACF)
```python
from statsmodels.graphics.tsaplots import plot_acf

plot_acf(monthly_sales_dt, lags=24)
plt.title('Autocorrelation — Monthly Sales')
plt.tight_layout()
plt.show()
```
> Mavi gölge dışına çıkan çubuklar = **anlamlı lag**
> Anlamlı lag → feature engineering'de kullan!

---

## 🧠 Kavramlar

| Kavram | Ne demek | Beyin anolojisi |
|---|---|---|
| **Trend** | Genel yön (yukarı/aşağı) | Uzun vadeli öğrenme |
| **Sezonalite** | Tekrar eden pattern | Sirkadyen ritim |
| **Residual** | Açıklanamayan kalan | Prediction error |
| **Autocorrelation** | Serinin kendisiyle korelasyonu | Hafıza konsolidasyonu |
| **Lag feature** | Geçmiş değer → şimdiki input | Hipokampüs sequence memory |
| **Stack** | Geniş → uzun format | Kağıtları üst üste koy |
| **Unstack** | Uzun → geniş format | Kağıtları yan yana aç |
| **PeriodIndex → DatetimeIndex** | `.to_timestamp()` | statsmodels için gerekli |

---

## 🔍 EDA Bulguları

- **Trend:** Taban her yıl yükseliyor (2015 Ocak ~5k → 2018 Ocak ~30k)
- **Sezonalite:** Her yıl Ekim-Kasım spike'ı (Black Friday etkisi)
- **Residual:** Sıfır etrafında rastgele → model için iyi işaret
- **Kategori:** Technology en yüksek & en volatil, Furniture/Office Supplies stabil

---

## ➡️ Sonraki Adım: Feature Engineering
- Lag features: `lag_1`, `lag_2`, `lag_3`, `lag_12`
- Rolling mean/std: 3 aylık, 6 aylık
- Tarih feature'ları: `month`, `quarter`, `year`
- Hedef: LightGBM için input hazırlamak