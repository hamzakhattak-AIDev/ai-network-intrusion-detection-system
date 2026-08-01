from datetime import datetime
import pandas as pd


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp} - INFO - {message}")


def derive_network_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derives 7 domain-specific ratio and timing features on the clean dataset."""
    df_engineered = df.copy()

    # Packet Ratio (Count Symmetry)
    df_engineered["Packet_Ratio"] = df_engineered["Total Fwd Packets"] / (df_engineered["Total Backward Packets"] + 1)

    # Payload Ratio (Volume Symmetry)
    df_engineered["Payload_Ratio"] = df_engineered["Total Length of Fwd Packets"] / (df_engineered["Total Length of Bwd Packets"] + 1)

    # Bytes Per Packet (Payload Density)
    total_bytes = (df_engineered["Total Length of Fwd Packets"]+ df_engineered["Total Length of Bwd Packets"])
    total_pkts = (df_engineered["Total Fwd Packets"]+ df_engineered["Total Backward Packets"])
    df_engineered["Bytes_Per_Packet"] = total_bytes / (total_pkts + 1e-6)

    #Traffic Asymmetry Score (-1.0 to +1.0)
    fwd_len = df_engineered["Total Length of Fwd Packets"]
    bwd_len = df_engineered["Total Length of Bwd Packets"]
    df_engineered["Traffic_Asymmetry"] = (fwd_len - bwd_len) / (fwd_len + bwd_len + 1e-6)

    # SYN-to-ACK Ratio (Handshake Abuse)
    df_engineered["SYN_ACK_Ratio"] = df_engineered["SYN Flag Count"] / (df_engineered["ACK Flag Count"] + 1)

    # IAT Burstiness Index (Timing Variation)
    df_engineered["IAT_Burstiness"] = df_engineered["Flow IAT Std"] / (df_engineered["Flow IAT Mean"] + 1e-6)

    #Active Ratio (Flow Duty Cycle)
    df_engineered["Active_Ratio"] = df_engineered["Active Mean"] / (df_engineered["Active Mean"] + df_engineered["Idle Mean"] + 1e-6)

    _log(f"Derived 7 new network features -> Shape: {df_engineered.shape[0]:,} rows x {df_engineered.shape[1]} cols")
    return df_engineered