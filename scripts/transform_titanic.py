import os
import pandas as pd
from extract_titanic import extract_data

def transform_data(raw_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    staged_dir = os.path.join(base_dir, 'data', 'staged')
    os.makedirs(staged_dir, exist_ok=True)

    # Load raw data
    df = pd.read_csv(raw_path)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    print("\n📌 Columns detected:", df.columns.tolist(), "\n")

    # -----------------------------
    # 1. Handling Missing Values
    # -----------------------------

    if 'age' in df.columns:
        df['age'] = df['age'].fillna(df['age'].median())

    if 'fare' in df.columns:
        df['fare'] = df['fare'].fillna(df['fare'].median())

    if 'embarked' in df.columns:
        df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

    if 'deck' in df.columns:
        df['deck'] = df['deck'].fillna("Unknown")

    if 'embark_town' in df.columns:
        df['embark_town'] = df['embark_town'].fillna("Unknown")

    # -----------------------------
    # 2. Feature Engineering
    # -----------------------------

    # Family size
    if 'sibsp' in df.columns and 'parch' in df.columns:
        df['familysize'] = df['sibsp'] + df['parch'] + 1

    # Is child (NEW feature)
    if 'age' in df.columns:
        df['is_child'] = (df['age'] < 12).astype(int)

    # Encode sex column
    if 'sex' in df.columns:
        df['sex_encoded'] = df['sex'].map({'male': 0, 'female': 1})

    # Encode embarked
    if 'embarked' in df.columns:
        df['embarked_encoded'] = df['embarked'].map({'C': 0, 'Q': 1, 'S': 2})

    # Age groups
    if 'age' in df.columns:
        df['age_group'] = pd.cut(
            df['age'],
            bins=[0, 12, 20, 40, 60, 120],
            labels=['Child', 'Teen', 'Adult', 'Middle-aged', 'Senior']
        )

    # -----------------------------
    # 3. Drop columns you don't need
    # -----------------------------
    drop_cols = ['alive', 'adult_male', 'who', 'alone']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # -----------------------------
    # 4. Save staged file
    # -----------------------------
    staged_path = os.path.join(staged_dir, 'titanic_transformed.csv')
    df.to_csv(staged_path, index=False)

    print(f"✅ Data transformed and saved at: {staged_path}")
    return staged_path


if __name__ == "__main__":
    raw_path = extract_data()
    transform_data(raw_path)
