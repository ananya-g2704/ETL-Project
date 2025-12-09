import os
import pandas as pd
from supabase import create_client, Client
from dotenv import load_dotenv


# Initialize Supabase Client
def get_supabase_client() -> Client:
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("Missing Supabase URL or Supabase KEY in .env")

    return create_client(url, key)


def load_to_supabase(staged_path: str, table_name: str = "titanic_data"):

    # Fix path if relative
    if not os.path.isabs(staged_path):
        base_dir = os.path.dirname(__file__)
        staged_path = os.path.abspath(os.path.join(base_dir, staged_path))

    print(f"Looking for the data file at: {staged_path}")

    if not os.path.exists(staged_path):
        print(f"Error: File not found at: {staged_path}")
        return

    try:
        supabase = get_supabase_client()

        df = pd.read_csv(staged_path)

        # Replace NaN with None for Supabase
        df = df.where(pd.notnull(df), None)

        total_rows = len(df)
        batch_size = 50

        print(f"\nLoading {total_rows} rows into '{table_name}'")

        for i in range(0, total_rows, batch_size):
            batch = df.iloc[i:i + batch_size].copy()
            records = batch.to_dict(orient="records")

            try:
                supabase.table(table_name).insert(records).execute()
                print(f"Inserted rows {i+1} to {min(i+batch_size, total_rows)}")

            except Exception as e:
                print(f"Error in batch {i//batch_size + 1}: {e}")

        print(f"\nFinished loading Titanic dataset into '{table_name}'")

    except Exception as e:
        print(f"Error loading data: {e}")


if __name__ == "__main__":
    staged_csv_path = os.path.join("..", "data", "staged", "titanic_transformed.csv")
    load_to_supabase(staged_csv_path)
