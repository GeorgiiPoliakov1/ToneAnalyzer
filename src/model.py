import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.utils import resample
import joblib
from scipy.sparse import vstack
import warnings
warnings.filterwarnings('ignore')


class SentimentRidgeModel:
    
    def __init__(self, alpha=1.0, max_features=30000, ngram_range=(1, 2, 3), use_balance=True):
        self.alpha = alpha
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.use_balance = use_balance
        self.vectorizer = None
        self.model = None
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
    
    def balance_data(self, X, y, sample_weights=None):
        df_temp = pd.DataFrame({'score': y})
        if sample_weights is not None:
            df_temp['weight'] = sample_weights
        else:
            df_temp['weight'] = 1.0
        
        oversample_classes = [1, 2, 3, 4]
        target_size = 3000
        
        balanced_indices = []
        
        for score in df_temp['score'].unique():
            class_indices = df_temp[df_temp['score'] == score].index.tolist()
            
            if score in oversample_classes and len(class_indices) < target_size:
                oversampled = resample(
                    class_indices,
                    replace=True,
                    n_samples=target_size,
                    random_state=42
                )
                balanced_indices.extend(oversampled)
            else:
                balanced_indices.extend(class_indices)
        
        X_balanced = X[balanced_indices]
        y_balanced = y.iloc[balanced_indices] if isinstance(y, pd.Series) else y[balanced_indices]
        weights_balanced = df_temp.loc[balanced_indices, 'weight'].values
        
        return X_balanced, y_balanced, weights_balanced
    
    def train(self, X_train_texts, y_train, X_val_texts=None, y_val=None):
        print("ОБУЧЕНИЕ МОДЕЛИ TF-IDF + RIDGE С БАЛАНСИРОВКОЙ")
        
        print("\n1. Создание TF-IDF признаков")
        self.create_vectorizer()
        X_train_tfidf = self.vectorizer.fit_transform(X_train_texts)
        print(f"   Размер матрицы признаков: {X_train_tfidf.shape}")
        print(f"   Плотность матрицы: {X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]) * 100:.2f}%")
        
        print("\n2. Балансировка данных.")
        if self.use_balance:
            X_balanced, y_balanced, sample_weights = self.balance_data(
                X_train_tfidf, y_train, 
                sample_weights=y_train.map(self.balance_weights) if isinstance(y_train, pd.Series) else None
            )
            print(f"   Размер после балансировки: {X_balanced.shape[0]} (было {X_train_tfidf.shape[0]})")
        else:
            X_balanced, y_balanced = X_train_tfidf, y_train
            sample_weights = y_train.map(self.balance_weights) if isinstance(y_train, pd.Series) else None
            if sample_weights is not None:
                sample_weights = sample_weights.values
        
        print("\n3. Обучение Ridge регрессии.")
        self.model = Ridge(
            alpha=self.alpha,
            random_state=42,
            max_iter=1000,
            tol=0.001
        )
        
        if sample_weights is not None:
            X_balanced_weighted = vstack([X_balanced] * 1)
            y_balanced_weighted = np.repeat(y_balanced, 1)
            self.model.fit(X_balanced, y_balanced, sample_weight=sample_weights)
        else:
            self.model.fit(X_balanced, y_balanced)
        
        train_pred = self.model.predict(X_balanced)
        train_pred_clipped = np.clip(train_pred, 1, 10)
        train_rmse = np.sqrt(mean_squared_error(y_balanced, train_pred_clipped))
        print(f"   Train RMSE: {train_rmse:.4f}")
        
        if X_val_texts is not None and y_val is not None:
            X_val_tfidf = self.vectorizer.transform(X_val_texts)
            val_pred = self.model.predict(X_val_tfidf)
            val_pred_clipped = np.clip(val_pred, 1, 10)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred_clipped))
            print(f"   Validation RMSE: {val_rmse:.4f}")
            
        print("\n Обучение завершено!")
        
    def predict(self, texts, clip=True):
        if self.vectorizer is None or self.model is None:
            raise ValueError("Модель не обучена! Сначала вызовите train()")
            
        X_tfidf = self.vectorizer.transform(texts)
        predictions = self.model.predict(X_tfidf)
        
        if clip:
            predictions = np.clip(predictions, 1, 10)
            
        return predictions
    
    def predict_with_confidence(self, texts):
        predictions = self.predict(texts, clip=False)
        clipped = np.clip(predictions, 1, 10)
        confidence = 1 - (np.abs(predictions - 5.5) / 4.5)
        confidence = np.clip(confidence, 0, 1)
        return clipped, confidence
    
    def evaluate(self, X_test_texts, y_test):
        print("ОЦЕНКА МОДЕЛИ")
        
        predictions = self.predict(X_test_texts, clip=True)
        
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = np.mean(np.abs(y_test - predictions))
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        errors_by_score = {}
        for score in sorted(y_test.unique()):
            mask = y_test == score
            if mask.sum() > 0:
                errors = np.abs(y_test[mask] - predictions[mask])
                errors_by_score[int(score)] = {
                    'count': mask.sum(),
                    'mean_error': errors.mean(),
                    'std_error': errors.std(),
                    'median_error': np.median(errors)
                }
        
        print(f"\nОсновные метрики:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  MAPE: {mape:.2f}%")
        
        print(f"\nОшибки по классам:")
        for score in errors_by_score:
            err = errors_by_score[score]
            print(f"  Оценка {score:2d} (n={err['count']:4d}): "
                  f"средняя ошибка = {err['mean_error']:.3f} ± {err['std_error']:.3f} "
                  f"(медиана={err['median_error']:.3f})")
        
        print(f"\nПримеры предсказаний:")
        indices = np.random.choice(len(X_test_texts), min(10, len(X_test_texts)), replace=False)
        for i, idx in enumerate(indices):
            _, confidence = self.predict_with_confidence([X_test_texts.iloc[idx]])
            print(f"  {i+1}. Истинная: {int(y_test.iloc[idx]):2d} -> "
                  f"Предсказанная: {predictions[idx]:.2f} | "
                  f"Ошибка: {abs(y_test.iloc[idx] - predictions[idx]):.2f} | "
                  f"Уверенность: {confidence[0]:.1%}")
            print(f"     Текст: {X_test_texts.iloc[idx][:150]}.")
        
        low_score_mask = y_test <= 4
        if low_score_mask.sum() > 0:
            low_score_rmse = np.sqrt(mean_squared_error(
                y_test[low_score_mask], 
                predictions[low_score_mask]
            ))
            print(f"\nДополнительная метрика для оценок 1-4: RMSE = {low_score_rmse:.4f} (n={low_score_mask.sum()})")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'errors_by_score': errors_by_score,
            'predictions': predictions
        }
    
    def save(self, filepath_prefix='kinopoisk_sentiment'):
        model_path = f"../models/{filepath_prefix}_model.joblib"
        vectorizer_path = f"../models/{filepath_prefix}_vectorizer.joblib"
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.vectorizer, vectorizer_path)
        
        print(f"\n Модель сохранена в {model_path}")
        print(f" Векторизатор сохранен в {vectorizer_path}")
        
    def load(self, filepath_prefix='kinopoisk_sentiment'):
        model_path = f"../models/{filepath_prefix}_model.joblib"
        vectorizer_path = f"../models/{filepath_prefix}_vectorizer.joblib"
        
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        
        print(f" Модель загружена из {model_path}")
        print(f" Векторизатор загружен из {vectorizer_path}")
    
    def get_feature_importance(self, top_n=20):
        if self.model is None or self.vectorizer is None:
            raise ValueError("Модель не обучена")
        
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.model.coef_
        
        feature_importance = list(zip(feature_names, coefficients))
        
        positive = sorted(feature_importance, key=lambda x: x[1], reverse=True)[:top_n]
        negative = sorted(feature_importance, key=lambda x: x[1])[:top_n]
        
        print("\nВАЖНОСТЬ ПРИЗНАКОВ:")
        print("\nТоп-20 позитивных признаков (увеличивают оценку):")
        for i, (feature, coef) in enumerate(positive, 1):
            print(f"  {i:2d}. {feature}: {coef:.4f}")
        
        print("\nТоп-20 негативных признаков (уменьшают оценку):")
        for i, (feature, coef) in enumerate(negative, 1):
            print(f"  {i:2d}. {feature}: {coef:.4f}")
        
        return positive, negative
