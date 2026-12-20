import pandas as pd
import numpy as np
from thefuzz import fuzz
import re
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.weightstats import DescrStatsW

PATH = 'data/autokz2019.csv'

#1 Загрузка и первичный осмотр данных

df = pd.read_csv(PATH, sep=';', decimal=',')
print(df.head(), end='\n\n')

print(f'Размер таблицы: {df.shape[0]} x {df.shape[1]}', end='\n\n')
print('Типы данных:\n', df.dtypes, end='\n\n', sep='')
print('Количество пропусков:\n', df.isna().sum(), sep='')

#Удалим лишние столбцы, не несущие аналитической ценности
columns_to_delete = [
    'Форма расчета',
    'Сегмент',
    'Тип клиента',
    'Модификация',
    'Локализация производства',
    'Сегментация Eng'
]

df = df.drop(columns=columns_to_delete)

#Переименование столбцов для удобства

print(df.columns, end='\n\n') #получаем стобцы для переименования
columns_to_rename = {
    'Год': 'year',
    'Месяц': 'month',
    'Компания': 'company',
    'Бренд': 'brand',
    'Модель': 'model',
    'Год выпуска': 'year_prod',
    'Страна-производитель': 'country',
    'Вид топлива': 'fuel',
    'Объём двиг, л,': 'volume',
    'Коробка передач': 'transmission',
    'Тип привода': 'drive',
    'Регион': 'region',
    'Наименование дилерского центра': 'dealer_name',
    'Количество': 'quantity',
    'Цена, USD': 'price',
    'Продажа, USD': 'sales',
    'Область': 'area',
    'Сегментация 2013': 'segmentation_2013',
    'Класс 2013': 'class_2013'
}

df = df.rename(columns=columns_to_rename)

#Удаляем полностью пустые строки и явные дубликаты
df = df.dropna(how='all')
df = df.drop_duplicates()

#2 Глубокая очистка и преобразование данных

#Страна производства
countries_to_rename = {
    'Германия': 'GER',
    'США': 'USA',
    'Австрия': 'AUS',
    'Республика Казахстан': 'KAZ',
    'Российская Федерация': 'RUS',
    'Корея': 'KOR',
    'Япония': 'JAP',
    'Таиланд': 'TAI',
    'Китай': 'CHI',
    'UK': 'UKI',
    'Узбекистан': 'UZB',
    'Венгрия': 'VEN',
    'Турция': 'TUR',
    'Испания': 'ISP',
    'Нидерланды': 'GOL',
    'Польша': 'POL',
    'Швеция': 'SWE',
    'Белоруссия': 'BRU',
    'Бельгия': 'BEL'
}
df['country'] = df['country'].map(countries_to_rename)
print(df['country'].unique())

#Вид топлива
print(df.loc[df['fuel'].isna()].shape[0])
fuel_to_rename = {
    'дизель': 'D',
    'бензин': 'F',
    'гибрид': 'HYB',
    'электро': 'E',
    'электричество': 'E'
}
df['fuel'] = df['fuel'].str.lower().str.replace(' ', '').map(fuel_to_rename)
print(df['fuel'].unique())

#Тип привода
drive_to_rename = {
    'передний': 'FWD',
    'quattro': 'AWD',
    'Задний': 'RWD',
    'Полный': 'AWD',
    'Передний': 'FWD',
    '4WD': 'AWD',
    '4 WD': 'AWD',
    '4X4': 'AWD',
    '4х4': 'AWD',
    '4x4': 'AWD',
    'Передний (FF)': 'FWD',
    'FF': 'FWD',
    'полный': 'AWD',
    '4Motion' : 'AWD'
}

drive_to_delete = [
    '4х2.2',
    '2 WD',
    '2WD',
    '4x2',
    '4х2',
    '4X2',
    'Астана',
    '0',
    '#Н/Д'
]
df['drive'] = df['drive'].replace(drive_to_rename)
df['drive'] = df['drive'].replace(drive_to_delete, np.nan)

print(df['drive'].unique())

#Числовые столбцы
df['quantity'] = df['quantity'].astype('Int64')
df[['price', 'sales']] = df[['price', 'sales']].astype(int)
df['year_prod'] = df['year_prod'].str.replace(r'\s+', '', regex=True).astype('Int64')

#Проверка типов
print(df.dtypes)

#Поиск и устранение аномалий
print(df.loc[df['quantity'] <= 0, 'quantity'].unique())
print(df.loc[df['price'] <= 0, 'price'].unique())
print(df.loc[df['sales'] <= 0, 'sales'].unique())

df['quantity'] = df['quantity'].abs()
df['sales'] = df['sales'].abs()

#Дата продажи
months_map = {
    "январь": 1, "февраль": 2, "март": 3, "апрель": 4,
    "май": 5, "июнь": 6, "июль": 7, "август": 8,
    "сентябрь": 9, "октябрь": 10, "ноябрь": 11, "декабрь": 12
}
df['month'] = df['month'].str.lower().map(months_map)

#Создаём столбец, не убирая время, чтобы сохранить функционал datetime
df['sale_date'] = (
    pd.to_datetime({
        'year': df['year'],
        'month': df['month'],
        'day': 1
    }) + pd.offsets.MonthEnd(0)
)
df = df.drop(columns=['year', 'month'])

#Название компании: неявные дубликаты в названиях дилерских центров
import re
def stripper(string: str):
    return re.sub(r'[\s.,-]+', '', string.lower())

companies = [
    'Mercur Auto', 'Автоцентр-Бавария', 'БИПЭК АВТО',
    'КВЦ-АВТО', 'Вираж', 'Меридиан АВТО', 'СемАЗ',
    'Hino Motors', 'Тойота Центр', 'VOLVO CAR',
    'Toyota City', 'Subaru Motor', 'Cadillac',
    'Авто Сити', 'Ford', 'Кристалл Авто',
    'Daewoo Bus', 'ASTER AUTO', 'Scania Central',
    'Равон Моторс', 'HYUNDAI MOTORS', 'Лексус',
    'Allur Auto', 'Hyundai Center', 'Hyundai Auto',
    'Hyundai Premium', 'Eurasia Motor', 'Сары Арка',
    'ALAN MOTORS', 'Nissan Center', 'Автомир-Центр',
    'АЦ КАМАЗ', 'Автоцентр КАМАЗ', 'Auto Trader'
]

dealer_map = {
    'Автоцентр КАМАЗ' : 'АЦ КАМАЗ'
}

#Удаляем неявные дубликаты
for company in companies:
    mask = df['dealer_name'].apply(stripper).str.contains(stripper(company))
    df.loc[mask, 'dealer_name'] = company
df['dealer_name'] = df['dealer_name'].replace(dealer_map)

#Вывод ещё не прописанных в companies названий дилерских центров
for company in sorted(df['dealer_name'].unique()):
    if company not in companies:
        print(company)

print(df['dealer_name'].unique())

#Удаляем неявные дубликаты в названиях компаний
company_map = {
    'Mercur Autos': 'Mercur Auto',
    'Хино Моторс Казахстан': 'Hino Motors',
    'Автокапитал': 'Autokapital',
    'Каспиан Моторс': 'Caspian Motors',
    'ММС Рус': 'MMC RUS',
    'Равон Моторс Казахстан': 'Ravon Motors Kazakstan'
}

df['company'] = df['company'].str.strip().replace(company_map)

print(sorted(df['company'].unique()))

#Объём двигателя: исправляем объёмы
df['volume'] = df['volume'].str.replace(r'[^0-9,.]', '', regex=True)
df['volume'] = df['volume'].str.replace(',', '.')
df['volume'] = df['volume'].replace('', np.nan)
df['volume'] = df['volume'].str.strip('.')

df['volume'] = df['volume'].astype('Float64')

#Меняем аномальные значения (при помощи фактчека)
df.loc[(df['brand'] == 'Chevrolet') & (df['model'] == 'Niva'), 'volume'] = 1.7
df.loc[(df['brand'] == 'Jaguar') & (df['model'] == 'I-Pace'), 'volume'] = 0
df.loc[(df['brand'] == 'Volkswagen') & (df['model'] == 'Polo'), 'volume'] = 1.6
df.loc[(df['brand'] == 'Isuzu') & (df['model'] == 'NMR'), 'volume'] = 3
df.loc[(df['brand'] == 'ANKAI') & (df['model'] == 'HFF6124G03EV3'), 'volume'] = 0

#Вывод всех моделей авто с потенциально некорректным объёмом двигателя
print(df.loc[df['volume'].astype(float) > 7, ['brand', 'model', 'volume']].sort_values('volume', ascending=False))

#Регион и область
df['region'] = df['region'].str.title()
df['area'] = df['area'].str.title()

#Тип трансмиссии
trans_dict = {
    'Автомат': ['S-tronic', 'S-Tronic', 'Tiptronic', 'АКПП', 'АКП',
    'Steptronic', 'AT', '6 АТ', '6АТ', '8AT', '6AT',
    'Powershift S6', '6 AT', '5 AT', '5AT',
    '7 DCT', '7DCT', 'DCT', '8 AT', '4 АТ', '4АТ', '4AT',
    '8АТ', '8 АТ', 'AMT', 'CVT', 'CVT (вариатор)',
    'CVT (вариATор)', 'CVT(вAриATор)',
    '7G-TRONIC', '9G-TRONIC', '12AT', '12АТ',
    '5АТ', '7АТ', '7AT', 'PDK', '8-ступ АКПП',
    '8АКПП', '8 АКПП Tiptronic S', '7 АКПП (PDK)',
    '7 АКПП PDK', '8 АКПП (PDK)', 'АТ', 'АT',
    '7 АКП', '7АКП', 'А/T', '8A', '7 DSG', '7DSG',
    '6 DSG', '6DSG', 'DSG', '6A', '6А', 'A/T', '9AT'],

    'Механика': ['5 МТ', 'MT', 'Мех.', '6 MT', '6MT', 'МКПП',
    '5МТ', 'МТ', '6 МТ', '6МТ', '5MT', '6M/T',
    'МT', 'М/T', 'M/T', 'МКП', '5M', '5М'],

    np.nan : ['8', '4WD', 'Передний', '0', '#Н/Д', 'TDI', 'РЕДУКТОР']
}

for k, v in trans_dict.items():
    for model in v:
        df.loc[df['transmission'].str.strip() == model, 'transmission'] = k

print(df['transmission'].unique())

#Финальные преобразования типов
df[[
    'fuel', 'transmission', 'drive', 'segmentation_2013', 'class_2013'
]] = df[[
    'fuel', 'transmission', 'drive', 'segmentation_2013', 'class_2013'
]].astype('category')

print(df.dtypes)

#Исследовательский анализ данных (EDA)
columns_for_eda = ['price', 'volume', 'year_prod']
visual_dict = {
    'price': ['Распределение цен', 'Цена'],
    'volume': ['Распределение объёмов двигателей', 'Объём двигателя'],
    'year_prod': ['Распределение годов выпуска', 'Год выпуска']
}

#Цены
plt.figure(figsize=(10, 5))
sns.kdeplot(
    data=df,
    x='price',
    weights='quantity',
    bw_adjust=1,
    fill=True
)

plt.title(visual_dict['price'][0])
plt.xlabel(visual_dict['price'][1])
plt.ylabel('Плотность вероятности')
plt.tight_layout()
plt.show()

#Аналог describe с учётом количества
price_clean = df[['price', 'quantity']].dropna()
price_clean = price_clean[price_clean['quantity'] > 0]

price_stats = DescrStatsW(
    price_clean['price'],
    weights=price_clean['quantity']
)

print('\n\n')
print(visual_dict['price'][1])
print('Количество автомобилей:', price_stats.nobs)
print('Среднее:', price_stats.mean)
print('Стандартное отклонение:', price_stats.std)
print('Минимум:', price_clean['price'].min())
print('Квартили:')
print(price_stats.quantile([0.1, 0.25, 0.5, 0.75, 0.9]))
print('Максимум:', price_clean['price'].max())

#Объёмы двигателей
plt.figure(figsize=(10, 5))
sns.kdeplot(
    data=df,
    x='volume',
    weights='quantity',
    bw_adjust=1,
    fill=True
)

plt.title(visual_dict['volume'][0])
plt.xlabel(visual_dict['volume'][1])
plt.ylabel('Плотность вероятности')
plt.tight_layout()
plt.show()

#Аналог describe с учётом количества
volume_clean = df[['volume', 'quantity']].dropna()
volume_clean = volume_clean[volume_clean['quantity'] > 0]

volume_stats = DescrStatsW(
    volume_clean['volume'],
    weights=volume_clean['quantity']
)

print('\n\n')
print(visual_dict['volume'][1])
print('Количество автомобилей:', volume_stats.nobs)
print('Среднее:', volume_stats.mean)
print('Стандартное отклонение:', volume_stats.std)
print('Минимум:', volume_clean['volume'].min())
print('Квартили:')
print(volume_stats.quantile([0.1, 0.25, 0.5, 0.75, 0.9]))
print('Максимум:', volume_clean['volume'].max())


#Год выпуска
df.groupby('year_prod')['quantity'].sum().sort_index().plot(
    kind='bar',
    figsize=(10, 5),
    rot=0
)

plt.title(visual_dict['year_prod'][0])
plt.xlabel(visual_dict['year_prod'][1])
plt.ylabel('Количество автомобилей')
plt.tight_layout()
plt.show()
print('\n\n')

#Продажи по брендам
brand = df.groupby('brand')['quantity'].sum().sort_values(ascending=False).head(10)
print(brand.div(brand.sum()))

#Продажи по моделям
models = df.groupby('model')['quantity'].sum().sort_values(ascending=False).head(10)
print(models.div(models.sum()))

#Продажи по регионам
regions = df.groupby('region')['quantity'].sum().sort_values(ascending=False).head(10)
print(regions.div(regions.sum()))

#Продажи по типам топлива
fuel = df.groupby('fuel')['quantity'].sum().sort_values(ascending=False)
print(fuel.div(fuel.sum()))

#Продажи по коробкам передач
trans = df.groupby('transmission')['quantity'].sum().sort_values(ascending=False)
print(trans.div(trans.sum()))


#Анализ рынка и позиции «Меркур Авто»

#Доля в разрезе брендов
brands = pd.pivot_table(
    df,
    index='brand',
    columns='company',
    values='quantity',
    aggfunc='sum',
    fill_value=0
)
brands = brands.div(brands.sum(axis=1), axis=0) * 100

print(brands['Mercur Auto'].sort_values(ascending=False))

#Доля в разрезе регионов
regions = pd.pivot_table(
    df,
    index='region',
    columns='company',
    values='quantity',
    aggfunc='sum',
    fill_value=0
)
regions = regions.div(regions.sum(axis=1), axis=0) * 100

print(regions['Mercur Auto'].sort_values(ascending=False))

#Доля в разрезе сегментов
segments = pd.pivot_table(
    df,
    index='segmentation_2013',
    columns='company',
    values='quantity',
    aggfunc='sum',
    fill_value=0
)
segments = segments.div(segments.sum(axis=1), axis=0) * 100

print(segments['Mercur Auto'].sort_values(ascending=False))

#Сравнение основных показателей автоцентра с общим рынком
print('ОБЩИЙ РЫНОК')
#средний чек
print('СРЕДНИЙ ЧЕК')
mask = df['company'] == 'Mercur Auto'
mercur = df.loc[mask]
market = df.loc[~mask]

print('Меркур Авто:',
    mercur['sales'].sum() / mercur['quantity'].sum(),
    'Остальной рынок',
    market['sales'].sum() / market['quantity'].sum(),
    sep='\n')

#структура продаж
print('СТРУКТУРА ПРОДАЖ')

structure_columns = {
    'brand': 'БРЕНДЫ',
    'region': 'РЕГИОНЫ',
    'segmentation_2013': 'СЕГМЕНТЫ'
}

for k, v in structure_columns.items():
    print(v)
    print('Меркур Авто:',
        (mercur.groupby(k)['quantity'].sum() / mercur['quantity'].sum() * 100).sort_values(ascending=False),
        'Остальной рынок',
        (market.groupby(k)['quantity'].sum() / market['quantity'].sum() * 100).sort_values(ascending=False),
        sep='\n'
    )

#Сохранение очищенного датасета
df.to_csv('autokz2019_clean.csv', index=0)