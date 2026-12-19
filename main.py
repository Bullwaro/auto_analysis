import pandas as pd
import numpy as np
from thefuzz import fuzz
import re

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

#Страны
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

#Топливо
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

#Типы данных
'''
df['year_prod'] = df['year_prod'].str.replace(r'\s', '', regex=True).astype('Int64')
df[[
    'country', 'fuel', 'drive', 'region', 'company', 'month', 'brand', 'segmentation_2013', 'class_2013'
]] = df[[
    'country', 'fuel', 'drive', 'region', 'company', 'month', 'brand', 'segmentation_2013', 'class_2013'
]].astype('category')
'''

df['quantity'] = df['quantity'].astype('Int64')
df[['price', 'sales']] = df[['price', 'sales']].astype(int)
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

#Неявные дубликаты в названиях дилерских центров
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

#Редактируем объём двигателя
df['volume'] = df['volume'].str.replace(r'[^0-9,.]', '', regex=True)
df['volume'] = df['volume'].str.replace(',', '.')
df['volume'] = df['volume'].replace('', np.nan)
print(df['volume'].unique())

volume_list = df['volume'].unique()
for t in volume_list:
    if isinstance(t, str) and re.search(r'[a-zA-ZА-Яа-я]', t):
        print(t)