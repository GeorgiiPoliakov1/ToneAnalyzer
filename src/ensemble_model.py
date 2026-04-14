import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import joblib
import warnings
warnings.filterwarnings('ignore')


class EnsembleSentimentModel:
    
    def __init__(self, max_features=30000, ngram_range=(1, 2), use_balance=True):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.use_balance = use_balance
        self.vectorizer = None
        self.ridge_model = None
        self.xgb_model = None
        self.meta_model = None
        self.balance_weights = {
            1: 12.0, 2: 10.0, 3: 8.0, 4: 6.0,
            5: 3.0, 6: 2.0, 7: 1.5, 8: 1.0, 9: 1.0, 10: 1.0
        }
    
    def create_vectorizer(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=2,
            max_df=0.8,
            sublinear_tf=True,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'(?u)\b\w+\b'
        )
    
    def get_sample_weights(self, y_train):
        if self.use_balance and isinstance(y_train, pd.Series):
            return y_train.map(self.balance_weights).values
        return None
    
    def train_ridge(self, X_train, y_train, sample_weights=None):
        print("Обучение Ridge регрессии...")
        self.ridge_model = Ridge(
            alpha=1.0,
            random_state=42,
            max_iter=1000,
            tol=0.001
        )
        
        if sample_weights is not None:
            self.ridge_model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            self.ridge_model.fit(X_train, y_train)
        
        ridge_pred = self.ridge_model.predict(X_train)
        ridge_pred_clipped = np.clip(ridge_pred, 1, 10)
        ridge_rmse = np.sqrt(mean_squared_error(y_train, ridge_pred_clipped))
        print(f"  Ridge Train RMSE: {ridge_rmse:.4f}")
        return ridge_pred
    
    def train_xgboost(self, X_train, y_train, sample_weights=None):
        print("Обучение XGBoost регрессии...")
        self.xgb_model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        
        if sample_weights is not None:
            self.xgb_model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            self.xgb_model.fit(X_train, y_train)
        
        xgb_pred = self.xgb_model.predict(X_train)
        xgb_pred_clipped = np.clip(xgb_pred, 1, 10)
        xgb_rmse = np.sqrt(mean_squared_error(y_train, xgb_pred_clipped))
        print(f"  XGBoost Train RMSE: {xgb_rmse:.4f}")
        return xgb_pred
    
    def train_meta_model(self, ridge_pred, xgb_pred, y_train):
        print("Обучение мета-модели...")
        meta_features = np.column_stack([ridge_pred, xgb_pred])
        
        self.meta_model = Ridge(
            alpha=0.5,
            random_state=42,
            max_iter=1000
        )
        self.meta_model.fit(meta_features, y_train)
        
        meta_pred = self.meta_model.predict(meta_features)
        meta_pred_clipped = np.clip(meta_pred, 1, 10)
        meta_rmse = np.sqrt(mean_squared_error(y_train, meta_pred_clipped))
        print(f"  Мета-модель Train RMSE: {meta_rmse:.4f}")
    
    def train(self, X_train_texts, y_train, X_val_texts=None, y_val=None):
        
        print("ОБУЧЕНИЕ АНСАМБЛЯ Ridge + XGBoost")
        
        
        print("\n1. Создание TF-IDF признаков...")
        self.create_vectorizer()
        X_train_tfidf = self.vectorizer.fit_transform(X_train_texts)
        print(f"   Размер матрицы признаков: {X_train_tfidf.shape}")
        
        sample_weights = self.get_sample_weights(y_train)
        
        print("\n2. Обучение базовых моделей...")
        ridge_pred = self.train_ridge(X_train_tfidf, y_train, sample_weights)
        xgb_pred = self.train_xgboost(X_train_tfidf, y_train, sample_weights)
        
        print("\n3. Обучение мета-модели...")
        self.train_meta_model(ridge_pred, xgb_pred, y_train)
        
        if X_val_texts is not None and y_val is not None:
            X_val_tfidf = self.vectorizer.transform(X_val_texts)
            val_pred = self.predict(X_val_tfidf)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            print(f"\n Validation RMSE: {val_rmse:.4f}")
        
        print("\n Обучение ансамбля завершено!")
    
    def predict(self, X, clip=True):
        ridge_pred = self.ridge_model.predict(X)
        xgb_pred = self.xgb_model.predict(X)
        
        meta_features = np.column_stack([ridge_pred, xgb_pred])
        predictions = self.meta_model.predict(meta_features)
        
        if clip:
            predictions = np.clip(predictions, 1, 10)
        
        return predictions
    
    def predict_single(self, text, clip=True):
        if self.vectorizer is None:
            raise ValueError("Векторизатор не загружен")
        
        X = self.vectorizer.transform([text])
        return self.predict(X, clip)[0]
    
    def predict_with_individual(self, X, clip=True):
        ridge_pred = self.ridge_model.predict(X)
        xgb_pred = self.xgb_model.predict(X)
        
        meta_features = np.column_stack([ridge_pred, xgb_pred])
        ensemble_pred = self.meta_model.predict(meta_features)
        
        if clip:
            ridge_pred = np.clip(ridge_pred, 1, 10)
            xgb_pred = np.clip(xgb_pred, 1, 10)
            ensemble_pred = np.clip(ensemble_pred, 1, 10)
        
        return {
            'ridge': ridge_pred,
            'xgboost': xgb_pred,
            'ensemble': ensemble_pred
        }
    
    def evaluate(self, X_test_texts, y_test):
        
        print("ОЦЕНКА АНСАМБЛЯ")
        
        
        X_test_tfidf = self.vectorizer.transform(X_test_texts)
        
        predictions_dict = self.predict_with_individual(X_test_tfidf, clip=True)
        
        results = {}
        for name, preds in predictions_dict.items():
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            mae = np.mean(np.abs(y_test - preds))
            results[name] = {'rmse': rmse, 'mae': mae}
        
        print(f"\nСравнение моделей:")
        print(f"  Ridge:      RMSE={results['ridge']['rmse']:.4f}, MAE={results['ridge']['mae']:.4f}")
        print(f"  XGBoost:    RMSE={results['xgboost']['rmse']:.4f}, MAE={results['xgboost']['mae']:.4f}")
        print(f"  Ensemble:   RMSE={results['ensemble']['rmse']:.4f}, MAE={results['ensemble']['mae']:.4f}")
        
        ensemble_preds = predictions_dict['ensemble']
        
        errors_by_score = {}
        for score in sorted(y_test.unique()):
            mask = y_test == score
            if mask.sum() > 0:
                errors = np.abs(y_test[mask] - ensemble_preds[mask])
                errors_by_score[int(score)] = {
                    'count': mask.sum(),
                    'mean_error': errors.mean(),
                    'std_error': errors.std()
                }
        
        print(f"\nОшибки ансамбля по классам:")
        for score in errors_by_score:
            err = errors_by_score[score]
            print(f"  Оценка {score:2d} (n={err['count']:4d}): "
                  f"средняя ошибка = {err['mean_error']:.3f} ± {err['std_error']:.3f}")
        
        print(f"\nПримеры предсказаний ансамбля:")
        indices = np.random.choice(len(X_test_texts), min(10, len(X_test_texts)), replace=False)
        for i, idx in enumerate(indices):
            print(f"  {i+1}. Истинная: {int(y_test.iloc[idx]):2d} -> "
                  f"Ridge: {predictions_dict['ridge'][idx]:.2f}, "
                  f"XGB: {predictions_dict['xgboost'][idx]:.2f}, "
                  f"Ensemble: {ensemble_preds[idx]:.2f}")
            print(f"     Текст: {X_test_texts.iloc[idx][:100]}...")
        
        return {
            'ridge': results['ridge'],
            'xgboost': results['xgboost'],
            'ensemble': results['ensemble'],
            'errors_by_score': errors_by_score,
            'predictions': ensemble_preds
        }
    
    def save(self, filepath_prefix='ensemble_sentiment'):
        model_path = f"../models/{filepath_prefix}_ridge.joblib"
        xgb_path = f"../models/{filepath_prefix}_xgb.joblib"
        meta_path = f"../models/{filepath_prefix}_meta.joblib"
        vectorizer_path = f"../models/{filepath_prefix}_vectorizer.joblib"
        
        joblib.dump(self.ridge_model, model_path)
        joblib.dump(self.xgb_model, xgb_path)
        joblib.dump(self.meta_model, meta_path)
        joblib.dump(self.vectorizer, vectorizer_path)
        
        print(f"\n Модели сохранены в ../models/")
    
    def load(self, filepath_prefix='ensemble_sentiment'):
        ridge_path = f"../models/{filepath_prefix}_ridge.joblib"
        xgb_path = f"../models/{filepath_prefix}_xgb.joblib"
        meta_path = f"../models/{filepath_prefix}_meta.joblib"
        vectorizer_path = f"../models/{filepath_prefix}_vectorizer.joblib"
        
        self.ridge_model = joblib.load(ridge_path)
        self.xgb_model = joblib.load(xgb_path)
        self.meta_model = joblib.load(meta_path)
        self.vectorizer = joblib.load(vectorizer_path)
        
        print(f" Модели загружены из ../models/")