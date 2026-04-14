import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import KinopoiskDataLoader
from ensemble_model import EnsembleSentimentModel


def check_and_load_data(data_dir="../data"):
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    
    train_path = os.path.join(data_dir, "train_data.csv")
    test_path = os.path.join(data_dir, "test_data.csv")
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("Найдены сохраненные данные. Загрузка...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print(f"Train: {len(train_df)} отзывов")
        print(f"Test: {len(test_df)} отзывов")
        return train_df, test_df
    else:
        print("CSV файлы не найдены. Загрузка из JSONL...")
        loader = KinopoiskDataLoader("../data/kinopoisk.jsonl")
        df = loader.prepare_data(clean=True, min_length=10)
        train_df, test_df = loader.split_data(df, test_size=0.2)
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        print(f"Данные сохранены в {train_path} и {test_path}")
        return train_df, test_df


def check_and_train_model(train_df, test_df, models_dir="../models"):
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    
    ridge_path = os.path.join(models_dir, "ensemble_sentiment_ridge.joblib")
    xgb_path = os.path.join(models_dir, "ensemble_sentiment_xgb.joblib")
    meta_path = os.path.join(models_dir, "ensemble_sentiment_meta.joblib")
    vectorizer_path = os.path.join(models_dir, "ensemble_sentiment_vectorizer.joblib")
    
    if all(os.path.exists(p) for p in [ridge_path, xgb_path, meta_path, vectorizer_path]):
        print("Найдена сохраненная модель. Загрузка...")
        model = EnsembleSentimentModel(max_features=30000, ngram_range=(1, 2), use_balance=True)
        model.load("ensemble_sentiment")
        return model
    else:
        print("Модель не найдена. Обучение новой...")
        model = EnsembleSentimentModel(max_features=30000, ngram_range=(1, 2), use_balance=True)
        model.train(
            train_df['clean_text'],
            train_df['score'],
            test_df['clean_text'],
            test_df['score']
        )
        model.save("ensemble_sentiment")
        return model


def test_sarcasm_and_irony(model):
    
    print("ТЕСТИРОВАНИЕ НА ПРИМЕРАХ С САРКАЗМОМ И ИРОНИЕЙ")
    
    
    test_cases = [
        {
            "text": "Ну просто гениальный фильм! Особенно момент, когда главный герой уснул на 20 минут экранного времени. Шедевр!",
            "expected": "низкая (сарказм)"
        },
        {
            "text": "О да, это лучшее, что я видел в своей жизни. 3 часа потраченного времени, которые никогда не верну. Браво режиссеру!",
            "expected": "низкая (сарказм)"
        },
        {
            "text": "Фильм такой хороший, что я дважды засыпал. Очень бодрит! Рекомендую всем, у кого проблемы со сном.",
            "expected": "низкая (ирония)"
        },
        {
            "text": "Какой прекрасный сюжет! Ничего не понятно, но зато очень громко. Люблю такие фильмы за глубину мысли.",
            "expected": "низкая (сарказм)"
        },
        {
            "text": "Актерская игра на высоте! Особенно у дерева на заднем плане. Оно переиграло всех.",
            "expected": "низкая (ирония)"
        },
        {
            "text": "Потрясающий фильм! Спецэффекты на уровне компьютерных игр 2005 года. Ностальгия просто зашкаливает!",
            "expected": "низкая (сарказм)"
        },
        {
            "text": "Очень реалистичный фильм. Потому что в реальной жизни тоже все взрывается через каждые 5 минут.",
            "expected": "низкая (ирония)"
        },
        {
            "text": "Сценарий просто блеск! Диалоги такие глубокие, что я ничего не понял. Видимо, я недостаточно умен для этого шедевра.",
            "expected": "низкая (сарказм)"
        },
        {
            "text": "Ну наконец-то нормальный фильм! А то уже все пересмотрел. Спасибо за еще один вечер, потраченный впустую.",
            "expected": "низкая (ирония)"
        },
        {
            "text": "Очень правдивый фильм. Потому что в жизни у всех такие же крутые тачки и такие же глупые враги.",
            "expected": "низкая (ирония)"
        },
        {
            "text": "Это просто шедевр мирового кинематографа! Я бы поставил 11 из 10, если бы можно было. Такого ужаса я давно не видел.",
            "expected": "низкая (сарказм)"
        },
        {
            "text": "Фильм супер! Очень понравился. Отличная игра актеров, прекрасный сюжет. Всем рекомендую к просмотру!",
            "expected": "высокая (искренний позитив)"
        },
        {
            "text": "Ужасный фильм. Зря потратил время и деньги. Скучно, неинтересно, актеры играют отвратительно.",
            "expected": "низкая (искренний негатив)"
        },
        {
            "text": "Нормальное кино. Не шедевр, но и не провал. На один раз посмотреть можно. Среднячок.",
            "expected": "средняя (нейтральный)"
        }
    ]
    
    results = []
    
    print("\nРезультаты тестирования:")
    
    print(f"{'№':<3} {'Оценка':<6} {'Тональность':<12} {'Текст (первые 60 символов)':<60}")
    
    
    for i, case in enumerate(test_cases, 1):
        score = model.predict_single(case["text"])
        
        if score <= 3:
            sentiment = "НЕГАТИВНЫЙ"
        elif score <= 7:
            sentiment = "НЕЙТРАЛЬНЫЙ"
        else:
            sentiment = "ПОЗИТИВНЫЙ"
        
        results.append({
            'id': i,
            'text': case["text"],
            'predicted_score': score,
            'sentiment': sentiment,
            'expected': case["expected"]
        })
        
        text_preview = case["text"][:57] + "..." if len(case["text"]) > 60 else case["text"]
        print(f"{i:<3} {score:<6.2f} {sentiment:<12} {text_preview:<60}")
    
    
    
    print("АНАЛИЗ САРКАЗМА И ИРОНИИ")
    
    
    sarcasm_cases = [r for r in results if "сарказм" in r['expected'] or "ирония" in r['expected']]
    
    if sarcasm_cases:
        avg_sarcasm = np.mean([r['predicted_score'] for r in sarcasm_cases])
        print(f"\nСредняя оценка для саркастичных/ироничных отзывов: {avg_sarcasm:.2f}")
        print("  (должна быть низкой, 1-4)")
        
        low_sarcasm = [r for r in sarcasm_cases if r['predicted_score'] <= 4]
        print(f"  Распознано как негативные: {len(low_sarcasm)} из {len(sarcasm_cases)}")
        
        high_sarcasm = [r for r in sarcasm_cases if r['predicted_score'] >= 7]
        if high_sarcasm:
            print(f"   Ошибочно распознано как позитивные: {len(high_sarcasm)} из {len(sarcasm_cases)}")
            for r in high_sarcasm:
                print(f"    - {r['text'][:80]}... оценка {r['predicted_score']:.2f}")
    return results
    

def main():
    print("СИСТЕМА АНАЛИЗА ТОНАЛЬНОСТИ ТЕКСТОВ")
    print("Версия с ансамблем Ridge + XGBoost")
    
    
    train_df, test_df = check_and_load_data()
    
    model = check_and_train_model(train_df, test_df)
    
    metrics = model.evaluate(test_df['clean_text'], test_df['score'])
    
    print(f"\nИтоговые метрики на тестовой выборке:")
    print(f"  RMSE: {metrics['ensemble']['rmse']:.4f}")
    print(f"  MAE:  {metrics['ensemble']['mae']:.4f}")
    
    test_sarcasm_and_irony(model)
if __name__ == "__main__":
    main()