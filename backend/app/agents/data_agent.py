
import pandas as pd
from sqlalchemy import text

from app.database import engine
from app.ml.preprocessing_v3 import FEATURE_COLUMNS
from app.agents.state import MortalityAgentState


def data_agent(state: MortalityAgentState):

    stay_id = state["stay_id"]

    columns = [
        "stay_id",
        "subject_id",
        *FEATURE_COLUMNS,
    ]

    query = text(f"""
        SELECT {", ".join(columns)}
        FROM ml.mortality_features_v3_clean
        WHERE stay_id = :stay_id
        LIMIT 1
    """)

    with engine.connect() as connection:
        df = pd.read_sql(
            query,
            connection,
            params={"stay_id": stay_id},
        )

    if df.empty:
        return {
            "error": f"ICU stay {stay_id} not found"
        }

    row = df.iloc[0]

    features = {
        column: (
            None if pd.isna(row[column])
            else float(row[column])
        )
        for column in FEATURE_COLUMNS
    }

    return {
        "subject_id": int(row["subject_id"]),
        "features": features,
    }
