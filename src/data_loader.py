import json
import re
from typing import List, Tuple, Optional
import pandas as pd
from pathlib import Path


class KinopoiskDataLoader:
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        
    def load_raw_data(self) -> List[dict]:
        data = []
        
        if not self.file_path.exists():
            raise FileNotFoundError(f"Файл {self.file_path} не найден")
        
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    record = json.loads(line)
                    data.append(record)
                except json.JSONDecodeError as e:
                    print(f"Ошибка в строке {line_num}: {e}")
                    continue
                    
        print(f"Загружено {len(data)} отзывов")
        return data
    
    def extract_text_and_score(self, raw_data: List[dict]) -> pd.DataFrame:
        records = []
        
        for record in raw_data:
            content = record.get('content', '')
            if not content:
                continue
                
            grade10 = record.get('grade10')
            if grade10 is None:
                continue
                
            try:
                score = int(grade10)
                if 1 <= score <= 10:
                    records.append({
                        'text': content,
                        'score': score,
                        'movie_name': record.get('movie_name', ''),
                        'review_id': record.get('review_id', '')
                    })
            except (ValueError, TypeError):
                continue
                
        df = pd.DataFrame(records)
        print(f"Извлечено {len(df)} отзывов с валидными оценками")
        print(f"Распределение оценок:\n{df['score'].value_counts().sort_index()}")
        
        return df
    
    def clean_text(self, text: str) -> str:
        text = text.lower()
        
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        text = re.sub(r'\S+@\S+', '', text)
        
        text = re.sub(r'[^а-яa-z\s]', '', text)
        
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def prepare_data(self, clean: bool = True, min_length: int = 10) -> pd.DataFrame:
        raw_data = self.load_raw_data()
        
        df = self.extract_text_and_score(raw_data)
        
        if clean:
            df['clean_text'] = df['text'].apply(self.clean_text)
        else:
            df['clean_text'] = df['text']
            
        df['text_length'] = df['clean_text'].str.len()
        df = df[df['text_length'] >= min_length]
        
        df = df.reset_index(drop=True)
        
        print(f"\nПосле очистки и фильтрации осталось {len(df)} отзывов")
        print(f"Средняя длина текста: {df['text_length'].mean():.1f} символов")
        
        return df
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        from sklearn.model_selection import train_test_split
        
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df['score']
        )
        
        print(f"\nРазделение данных:")
        print(f"  Train: {len(train_df)} отзывов")
        print(f"  Test: {len(test_df)} отзывов")
        print(f"  Train распределение:\n{train_df['score'].value_counts().sort_index()}")
        
        return train_df, test_df