import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

# Загрузка датасета
df = sns.load_dataset("diamonds")

# Просмотр данных
print(df.head())
print(df.info())
print(df.isnull().sum())


# Удаление пропусков
df = df.dropna()

# Приведение категориальных признаков
categorical_cols = ['cut', 'color', 'clarity']

for col in categorical_cols:
    df[col] = df[col].astype('category')

# Визуализация Seaborn

# 1. Histogram + KDE
plt.figure(figsize=(8, 5))

sns.histplot(
    df['price'],
    kde=True
)

plt.title("Распределение цен алмазов")
plt.xlabel("Цена")
plt.ylabel("Количество")

plt.show()


# 2. Scatterplot
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x='carat',
    y='price',
    hue='cut'
)

plt.title("Зависимость цены от карата")
plt.xlabel("Карат")
plt.ylabel("Цена")

plt.show()


# 3. Boxplot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x='cut',
    y='price'
)

plt.title("Распределение цены по качеству огранки")
plt.xlabel("Огранка")
plt.ylabel("Цена")

plt.show()


# 4. Heatmap корреляций
plt.figure(figsize=(10, 7))

corr = df.select_dtypes(include='number').corr()

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm'
)

plt.title("Корреляция числовых признаков")

plt.show()

# Визуализация Plotly

# 1. Scatterplot
fig = px.scatter(
    df,
    x='carat',
    y='price',
    color='cut',
    title='Scatterplot: carat vs price'
)

fig.show()


# 2. Line Plot
avg_price = df.groupby('carat')['price'].mean().reset_index()

fig = px.line(
    avg_price,
    x='carat',
    y='price',
    title='Средняя цена по карату'
)

fig.show()


# 3. Bar Chart
cut_counts = df['cut'].value_counts().reset_index()
cut_counts.columns = ['cut', 'count']

fig = px.bar(
    cut_counts,
    x='cut',
    y='count',
    title='Количество алмазов по типу огранки'
)

fig.show()


# 4. Heatmap
fig = px.imshow(
    corr,
    text_auto=True,
    title='Heatmap корреляций'
)

fig.show()


# 5. Интерактивный элемент
# animation_frame = интерактивный слайдер

fig = px.scatter(
    df,
    x='carat',
    y='price',
    color='cut',
    animation_frame='color',
    title='Интерактивный scatterplot'
)

fig.show()


# Сравнение библиотек

print("\nСравнение Seaborn и Plotly:")

print("""
Seaborn:
- удобен для статистической визуализации;
- простой синтаксис;
- статические графики.

Plotly:
- интерактивные графики;
- поддержка dropdown/sliders;
- подходит для дашбордов и веб-приложений.
""")