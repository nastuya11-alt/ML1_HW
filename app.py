import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Прогноз стоимости автомобиля', layout='wide')

@st.cache_resource
def load_artifacts():
    with (ROOT / 'model.pickle').open('rb') as f:
        model = pickle.load(f)
    with (ROOT / 'preprocessing.pickle').open('rb') as f:
        prep = pickle.load(f)
    return model, prep

def prepare(df, prep):
    cats = list(prep['cat_features'])
    encoder = prep['encoder']
    names = list(prep['feature_names'])
    encoded_names = list(encoder.get_feature_names_out(cats))
    numeric = [c for c in names if c not in encoded_names]
    required = numeric + cats
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    x = df[required].copy()
    for c in numeric + ['seats']:
        x[c] = pd.to_numeric(x[c].astype('string').str.split().str[0], errors='coerce').astype(float)
        x[c] = x[c].replace([np.inf, -np.inf], np.nan)
    x = x.fillna(prep['medians'])
    for c in ['engine', 'seats']:
        x[c] = x[c].astype(int)
    if x.isna().any().any():
        raise ValueError('Остались пропуски в признаках: ' + ', '.join(x.columns[x.isna().any()]))
    unknown = {c: int((~x[c].isin(values)).sum()) for c, values in zip(cats, encoder.categories_)}
    encoded = pd.DataFrame(encoder.transform(x[cats]), columns=encoded_names, index=x.index)
    return pd.concat([x[numeric], encoded], axis=1)[names], x, unknown

st.title('Прогноз стоимости подержанных автомобилей')
st.caption('Ridge-регрессия. Модель уже обучена, повторное обучение не выполняется.')
try:
    model, prep = load_artifacts()
    names = list(prep['feature_names'])
    if list(getattr(model, 'feature_names_in_', names)) != names or model.n_features_in_ != len(names):
        raise ValueError('Порядок признаков модели и предобработки не совпадает.')
except Exception as exc:
    st.error(f'Не удалось загрузить модель: {exc}')
    st.stop()

uploaded = st.file_uploader('Загрузите тестовый CSV', type=['csv'])
eda, prediction, weights = st.tabs(['Анализ данных', 'Прогноз стоимости', 'Коэффициенты модели'])
raw = None
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        if raw.empty:
            raise ValueError('Файл не содержит объектов.')
    except Exception as exc:
        st.error(f'Ошибка чтения CSV: {exc}')
        raw = None

with eda:
    st.caption('Графики описывают загруженную выборку, а не обучающие данные.')
    if raw is None:
        st.info('Загрузите CSV для анализа данных.')
    else:
        a, b, c = st.columns(3)
        a.metric('Объекты', len(raw)); b.metric('Столбцы', raw.shape[1]); c.metric('Пропуски', int(raw.isna().sum().sum()))
        st.dataframe(raw.head(20))
        data = raw.copy()
        for col in ['mileage', 'engine', 'max_power']:
            if col in data:
                data[col] = pd.to_numeric(data[col].astype('string').str.split().str[0], errors='coerce')
        num = data.select_dtypes(include='number').replace([np.inf, -np.inf], np.nan)
        if len(num.columns):
            col = st.selectbox('Числовой признак', num.columns)
            bins = st.slider('Количество интервалов', 10, 80, 30)
            fig, ax = plt.subplots(figsize=(8, 3.5)); ax.hist(num[col].dropna(), bins=bins, color='#3976a8', edgecolor='white'); ax.set(xlabel=col, ylabel='Количество'); st.pyplot(fig); plt.close(fig)
            if len(num.columns) > 1:
                corr = num.corr(); fig, ax = plt.subplots(figsize=(8, 6)); im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm'); ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha='right'); ax.set_yticks(range(len(corr)), corr.columns)
                for i in range(len(corr)):
                    for j in range(len(corr)):
                        ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center', fontsize=8)
                fig.colorbar(im, ax=ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        cats = [c for c in prep['cat_features'] if c in raw]
        if cats:
            cat = st.selectbox('Категориальный признак', cats); st.bar_chart(raw[cat].value_counts())
        if 'selling_price' in num and len(num.columns) > 1:
            col = st.selectbox('Связь с ценой', [c for c in num if c != 'selling_price']); st.scatter_chart(num, x=col, y='selling_price')

with prediction:
    if raw is None:
        st.info('Загрузите CSV с характеристиками автомобилей. Столбец selling_price необязателен.')
    else:
        try:
            x, cleaned, unknown = prepare(raw, prep)
            for col, count in unknown.items():
                if count:
                    st.warning(f'{col}: неизвестные категории в {count} строках. Энкодер обработает их как нулевой набор индикаторов.')
            pred = model.predict(x)
            result = raw.copy(); result['predicted_price'] = pred
            st.metric('Средний прогноз', f'{pred.mean():,.0f}')
            if (pred < 0).any():
                st.warning('Модель выдала отрицательные прогнозы. Они оставлены без изменения.')
            st.dataframe(result)
            st.download_button('Скачать прогнозы CSV', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
            if 'selling_price' in raw:
                y = pd.to_numeric(raw['selling_price'], errors='coerce').to_numpy(dtype=float); valid = np.isfinite(y)
                if valid.any():
                    st.subheader('Качество на загруженных данных')
                    a,b,c,d = st.columns(4)
                    a.metric('R²', f'{r2_score(y[valid], pred[valid]):.4f}' if valid.sum() > 1 else 'н/д')
                    b.metric('MSE', f'{mean_squared_error(y[valid], pred[valid]):.3g}')
                    c.metric('MAE', f'{mean_absolute_error(y[valid], pred[valid]):,.0f}')
                    positive = valid & (y > 0)
                    d.metric('Ошибка ≤ 10%', f'{np.mean(np.abs(pred[positive]-y[positive])/y[positive] <= .1):.1%}' if positive.any() else 'н/д')
        except Exception as exc:
            st.error(f'Не удалось получить прогноз: {exc}')

with weights:
    st.subheader('Коэффициенты Ridge')
    coef = pd.DataFrame({'Признак': names, 'Коэффициент': np.asarray(model.coef_).ravel()}).sort_values('Коэффициент')
    fig, ax = plt.subplots(figsize=(9, max(5, len(coef)*.3))); ax.barh(coef['Признак'], coef['Коэффициент'], color=np.where(coef['Коэффициент'] >= 0, '#3976a8', '#bd584c')); ax.axvline(0, color='black', linewidth=.8); ax.set_xlabel('Коэффициент'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.dataframe(coef, hide_index=True)
    st.caption('Числовые признаки не стандартизированы, поэтому абсолютные величины коэффициентов нельзя напрямую сравнивать как важность признаков. Для категорий коэффициент измеряется относительно исключённой базовой категории.')
