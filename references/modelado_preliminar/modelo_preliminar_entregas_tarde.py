import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

D = '/mnt/user-data/uploads/Investigación en datascience/Procesamiento/Datasets/'
rd = lambda f, **k: pd.read_csv(D + f, **k)

o = rd('olist_orders_dataset.csv', parse_dates=['order_purchase_timestamp', 'order_delivered_customer_date', 'order_estimated_delivery_date'])
items = rd('olist_order_items_dataset.csv')
prod = rd('olist_products_dataset.csv')
cat_tr = rd('product_category_name_translation.csv')
sell = rd('olist_sellers_dataset.csv')
cust = rd('olist_customers_dataset.csv')
geo = rd('olist_geolocation_dataset.csv')

# ---- base: delivered orders with customer date and estimated date
d = o[o.order_status == 'delivered'].dropna(subset=['order_delivered_customer_date', 'order_estimated_delivery_date']).copy()
d['y'] = (d.order_delivered_customer_date > d.order_estimated_delivery_date).astype(int)
d['lt'] = (d.order_delivered_customer_date - d.order_purchase_timestamp).dt.total_seconds() / 86400
d['est_days'] = (d.order_estimated_delivery_date - d.order_purchase_timestamp).dt.total_seconds() / 86400

# ---- order-level aggregates from items (known at purchase)
ia = items.groupby('order_id').agg(n_items=('order_item_id', 'count'), price=('price', 'sum'),
                                   freight=('freight_value', 'sum'), seller_id=('seller_id', 'first'),
                                   product_id=('product_id', 'first')).reset_index()
prod['vol_cm3'] = prod.product_length_cm * prod.product_height_cm * prod.product_width_cm
prod = prod.merge(cat_tr, on='product_category_name', how='left')
prod['category'] = prod.product_category_name_english.fillna('missing')
ia = ia.merge(prod[['product_id', 'category', 'product_weight_g', 'vol_cm3', 'product_photos_qty']], on='product_id', how='left')
d = d.merge(ia, on='order_id', how='left')
d = d.merge(cust[['customer_id', 'customer_zip_code_prefix', 'customer_state']], on='customer_id', how='left')
d = d.merge(sell[['seller_id', 'seller_zip_code_prefix', 'seller_state']], on='seller_id', how='left')

# ---- distance seller-customer from zip centroids
gz = geo.groupby('geolocation_zip_code_prefix')[['geolocation_lat', 'geolocation_lng']].mean()
def coords(col):
    m = gz.reindex(d[col].values).values
    return m[:, 0], m[:, 1]
la1, lo1 = coords('seller_zip_code_prefix')
la2, lo2 = coords('customer_zip_code_prefix')
R = 6371.0
p1, p2 = np.radians(la1), np.radians(la2)
dphi, dl = p2 - p1, np.radians(lo2 - lo1)
a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
d['distance_km'] = 2 * R * np.arcsin(np.sqrt(a))

# ---- calendar
d['month'] = d.order_purchase_timestamp.dt.month
d['dow'] = d.order_purchase_timestamp.dt.dayofweek
d['hour'] = d.order_purchase_timestamp.dt.hour

# ---- chronological split (same cutoffs as the profiling)
d = d.sort_values('order_purchase_timestamp').reset_index(drop=True)
n = len(d)
c1 = d.order_purchase_timestamp.iloc[int(.70 * n)]
c2 = d.order_purchase_timestamp.iloc[int(.85 * n)]
train_mask = d.order_purchase_timestamp < c1
p0 = d.loc[train_mask, 'y'].mean()
lt_med = d.loc[train_mask, 'lt'].median()

# ---- seller history using only earlier orders (expanding, shifted)
g = d.groupby('seller_id')
d['s_n_prior'] = g.cumcount()
d['s_late_prior'] = g['y'].transform(lambda s: s.shift(1).fillna(0).cumsum())
d['s_lt_prior'] = g['lt'].transform(lambda s: s.shift(1).fillna(0).cumsum())
k = 20
d['s_rate'] = (d.s_late_prior + k * p0) / (d.s_n_prior + k)
d['s_lt_mean'] = np.where(d.s_n_prior > 0, d.s_lt_prior / d.s_n_prior.clip(lower=1), lt_med)

num = ['est_days', 'n_items', 'price', 'freight', 'product_weight_g', 'vol_cm3', 'product_photos_qty',
       'distance_km', 'month', 'dow', 'hour', 's_rate', 's_n_prior', 's_lt_mean']
cat = ['category', 'seller_state', 'customer_state']

tr, va, te = d[d.order_purchase_timestamp < c1], d[(d.order_purchase_timestamp >= c1) & (d.order_purchase_timestamp < c2)], d[d.order_purchase_timestamp >= c2]

def metrics(y, p, name):
    y = np.asarray(y); p = np.asarray(p)
    order = np.argsort(-p)
    top = max(1, int(0.10 * len(p)))
    lift = y[order[:top]].mean() / y.mean()
    return {'modelo': name, 'ROC-AUC': roc_auc_score(y, p), 'PR-AUC': average_precision_score(y, p),
            'Brier': brier_score_loss(y, p), 'LogLoss': log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            'Tasa_real': y.mean(), 'Tasa_predicha_media': p.mean(), 'Lift_top10%': lift}

rows = []
# baseline 0: prevalence
rows.append(metrics(te.y, np.full(len(te), tr.y.mean()), 'Base: prevalencia (train)'))
# baseline 1: seller history alone
rows.append(metrics(te.y, te.s_rate, 'Base: tasa histórica del vendedor'))

# logistic regression
num_imp = SimpleImputer(strategy='median').fit(tr[num])
sc = StandardScaler().fit(num_imp.transform(tr[num]))
oh = OneHotEncoder(handle_unknown='ignore', min_frequency=50).fit(tr[cat].fillna('missing'))
def X_lr(df):
    return np.hstack([sc.transform(num_imp.transform(df[num])), oh.transform(df[cat].fillna('missing')).toarray()])
lr = LogisticRegression(max_iter=2000, C=1.0).fit(X_lr(tr), tr.y)
p_lr_va, p_lr_te = lr.predict_proba(X_lr(va))[:, 1], lr.predict_proba(X_lr(te))[:, 1]
rows.append(metrics(va.y, p_lr_va, 'Regresión logística (validación)'))
rows.append(metrics(te.y, p_lr_te, 'Regresión logística (prueba)'))

# gradient boosting (HistGradientBoosting) with categorical features
oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, encoded_missing_value=-1).fit(tr[cat].fillna('missing'))
def X_gb(df):
    return np.hstack([oe.transform(df[cat].fillna('missing')), df[num].values.astype(float)])
cat_idx = list(range(len(cat)))
gb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=100,
                                    l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                    n_iter_no_change=20, random_state=42,
                                    categorical_features=cat_idx)
gb.fit(X_gb(tr), tr.y)
p_gb_va, p_gb_te = gb.predict_proba(X_gb(va))[:, 1], gb.predict_proba(X_gb(te))[:, 1]
rows.append(metrics(va.y, p_gb_va, 'Gradient boosting (validación)'))
rows.append(metrics(te.y, p_gb_te, 'Gradient boosting (prueba)'))

res = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print('cut70', c1, 'cut85', c2)
print('train', len(tr), 'val', len(va), 'test', len(te), '| tasa train', round(tr.y.mean() * 100, 2), 'val', round(va.y.mean() * 100, 2), 'test', round(te.y.mean() * 100, 2))
print(res.round(4).to_string(index=False))

# calibration on test: deciles
cal = pd.DataFrame({'p': p_gb_te, 'y': te.y.values})
cal['bin'] = pd.qcut(cal.p, 10, duplicates='drop')
print('\nCalibración GB en prueba (deciles):')
print(cal.groupby('bin', observed=True).agg(p_media=('p', 'mean'), tasa_real=('y', 'mean'), n=('y', 'size')).round(4).to_string())

# permutation importance proxy: GB feature importance via permutation on a sample of test
from sklearn.inspection import permutation_importance
Xte = X_gb(te)
sample = np.random.RandomState(0).choice(len(te), size=min(8000, len(te)), replace=False)
pi = permutation_importance(gb, Xte[sample], te.y.values[sample], scoring='average_precision', n_repeats=3, random_state=0)
names = cat + num
imp = pd.Series(pi.importances_mean, index=names).sort_values(ascending=False)
print('\nImportancia por permutación (caída de PR-AUC, muestra de prueba):')
print(imp.round(5).to_string())

res.round(4).to_csv('/mnt/user-data/outputs/resultados_metricas.csv', index=False)
print('\nsaved metrics csv')
