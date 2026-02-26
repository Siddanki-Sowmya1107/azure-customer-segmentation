# train_segment.py
import struct
import numpy as np
import pandas as pd
import pyodbc

from azure.identity import DefaultAzureCredential
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# ========= CONFIG (update if needed) =========
SERVER = "sql-custseg.database.windows.net"
DATABASE = "free-sql-db-6009992"

FEATURES_TABLE = "dbo.CustomerFeatures"
SEGMENTS_TABLE = "dbo.CustomerSegments"
PROFILES_TABLE = "dbo.ClusterProfiles"

# Keep k fixed for stable, interpretable segments (recruiter-friendly)
K = 5

FEATURE_COLS = [
    "RecencyDays",
    "FrequencyOrders",
    "MonetaryTotal",
    "AvgOrderValue",
    "AvgItemsPerOrder",
    "DistinctProducts",
    "ReturnLineRate",
    "CustomerLifetimeDays",
]


def get_sql_connection() -> pyodbc.Connection:
    """
    Connect to Azure SQL using Entra token (Managed Identity in AML jobs).
    Assumes:
    - AML workspace (or compute) has Managed Identity enabled
    - That identity is granted access in Azure SQL DB.
    """
    credential = DefaultAzureCredential()
    access_token = credential.get_token("https://database.windows.net/.default").token

    # SQL ODBC expects UTF-16-LE encoded access token
    token_bytes = access_token.encode("utf-16-le")

    SQL_COPT_SS_ACCESS_TOKEN = 1256
    token_struct = struct.pack("=i", len(token_bytes)) + token_bytes

    conn = pyodbc.connect(
        "Driver={ODBC Driver 17 for SQL Server};"
        f"Server=tcp:{SERVER},1433;"
        f"Database={DATABASE};"
        "Encrypt=yes;TrustServerCertificate=no;"
        "Connection Timeout=60;",
        attrs_before={SQL_COPT_SS_ACCESS_TOKEN: token_struct},
    )
    return conn


def load_customer_features(conn: pyodbc.Connection) -> pd.DataFrame:
    df = pd.read_sql(f"SELECT * FROM {FEATURES_TABLE};", conn)

    # Basic checks
    if "CustomerID" not in df.columns:
        raise ValueError("CustomerID column not found in CustomerFeatures.")
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns in CustomerFeatures: {missing}")

    # Drop null CustomerID rows (should be none, but safe)
    df = df.dropna(subset=["CustomerID"]).copy()
    return df


def preprocess_features(df: pd.DataFrame) -> np.ndarray:
    """
    Outlier handling:
    - Cap extreme values at 99th percentile for key columns
    - Log-transform spend-related columns to reduce heavy tails
    - Standardize features
    """
    X = df[FEATURE_COLS].copy().fillna(0)

    # Cap outliers (winsorize)
    for col in ["MonetaryTotal", "AvgOrderValue", "AvgItemsPerOrder", "FrequencyOrders"]:
        cap = X[col].quantile(0.99)
        X[col] = np.minimum(X[col], cap)

    # Log transform heavy-tailed spend
    X["MonetaryTotal"] = np.log1p(X["MonetaryTotal"])
    X["AvgOrderValue"] = np.log1p(X["AvgOrderValue"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled


def train_kmeans(X_scaled: np.ndarray, k: int = K) -> np.ndarray:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_scaled)
    return labels


def assign_segment_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign *unique* segment names per cluster based on R/F/M ranking.
    This guarantees 5 distinct segment names for 5 clusters.
    """
    stats = df.groupby("ClusterLabel").agg(
        Recency=("RecencyDays", "mean"),
        Frequency=("FrequencyOrders", "mean"),
        Monetary=("MonetaryTotal", "mean"),
        Customers=("CustomerID", "count"),
    )

    # Score: high monetary good, high frequency good, low recency good
    stats["Score"] = (
        stats["Monetary"].rank(ascending=False)
        + stats["Frequency"].rank(ascending=False)
        + stats["Recency"].rank(ascending=True)
    )

    ordered = stats.sort_values("Score").index.tolist()
    if len(ordered) != K:
        raise ValueError(f"Expected {K} clusters, got {len(ordered)}.")

    # Map clusters to distinct business-friendly labels
    name_map = {
        ordered[0]: "VIP / Loyal",
        ordered[1]: "Frequent Buyers",
        ordered[2]: "Big Spenders",
        ordered[3]: "Regular",
        ordered[4]: "At Risk / Hibernating",
    }

    df["SegmentName"] = df["ClusterLabel"].map(name_map)
    return df


def ensure_tables(conn: pyodbc.Connection) -> None:
    cur = conn.cursor()

    # CustomerSegments table
    cur.execute(f"""
    IF OBJECT_ID('{SEGMENTS_TABLE}','U') IS NULL
    BEGIN
      CREATE TABLE {SEGMENTS_TABLE} (
          CustomerID BIGINT PRIMARY KEY,
          ClusterLabel INT,
          SegmentName NVARCHAR(100),
          UpdatedAt DATETIME DEFAULT GETDATE()
      );
    END
    """)

    # ClusterProfiles table
    cur.execute(f"""
    IF OBJECT_ID('{PROFILES_TABLE}','U') IS NULL
    BEGIN
      CREATE TABLE {PROFILES_TABLE} (
          ClusterLabel INT,
          SegmentName NVARCHAR(100),
          Customers INT,
          AvgRecencyDays FLOAT,
          AvgFrequency FLOAT,
          AvgMonetary FLOAT,
          AvgAOV FLOAT,
          AvgItemsPerOrder FLOAT,
          AvgProductVariety FLOAT,
          AvgReturnRate FLOAT,
          AvgLifetimeDays FLOAT,
          UpdatedAt DATETIME DEFAULT GETDATE()
      );
    END
    """)
    conn.commit()


def write_outputs(conn: pyodbc.Connection, df: pd.DataFrame) -> None:
    cur = conn.cursor()
    ensure_tables(conn)

    # Overwrite segments
    cur.execute(f"DELETE FROM {SEGMENTS_TABLE};")
    conn.commit()

    seg_rows = df[["CustomerID", "ClusterLabel", "SegmentName"]].dropna().copy()

    # Insert
    cur.fast_executemany = True
    cur.executemany(
        f"INSERT INTO {SEGMENTS_TABLE} (CustomerID, ClusterLabel, SegmentName) VALUES (?,?,?)",
        list(seg_rows.itertuples(index=False, name=None)),
    )
    conn.commit()

    # Build profiles
    profiles = df.groupby(["ClusterLabel", "SegmentName"]).agg(
        Customers=("CustomerID", "count"),
        AvgRecencyDays=("RecencyDays", "mean"),
        AvgFrequency=("FrequencyOrders", "mean"),
        AvgMonetary=("MonetaryTotal", "mean"),
        AvgAOV=("AvgOrderValue", "mean"),
        AvgItemsPerOrder=("AvgItemsPerOrder", "mean"),
        AvgProductVariety=("DistinctProducts", "mean"),
        AvgReturnRate=("ReturnLineRate", "mean"),
        AvgLifetimeDays=("CustomerLifetimeDays", "mean"),
    ).reset_index()

    # Overwrite profiles
    cur.execute(f"DELETE FROM {PROFILES_TABLE};")
    conn.commit()

    cur.executemany(
        f"""
        INSERT INTO {PROFILES_TABLE}
        (ClusterLabel, SegmentName, Customers, AvgRecencyDays, AvgFrequency, AvgMonetary, AvgAOV,
         AvgItemsPerOrder, AvgProductVariety, AvgReturnRate, AvgLifetimeDays)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """,
        list(profiles.itertuples(index=False, name=None)),
    )
    conn.commit()

    print("Inserted CustomerSegments rows:", len(seg_rows))
    print("ClusterProfiles rows:", len(profiles))
    print("\nSegment distribution:\n", seg_rows["SegmentName"].value_counts())


def main() -> None:
    conn = get_sql_connection()

    df = load_customer_features(conn)
    X_scaled = preprocess_features(df)

    df["ClusterLabel"] = train_kmeans(X_scaled, k=K)
    df = assign_segment_names(df)

    write_outputs(conn, df)

    conn.close()
    print("\nDone ✅")


if __name__ == "__main__":
    main()
