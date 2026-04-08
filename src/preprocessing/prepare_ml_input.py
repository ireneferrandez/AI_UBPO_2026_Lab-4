import pandas as pd
import os

def prepare_ml_input():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    input_path = os.path.join(base_dir, "data", "processed", "observations_valid.csv")
    output_features_path = os.path.join(base_dir, "data", "processed", "model_features.csv")
    output_labels_path = os.path.join(base_dir, "data", "processed", "model_labels.csv")

    #TASK 1
    print("=== ML Input Preparation: Loading and Conversion ===")
    if not os.path.exists(input_path):
        print(f"Error: No se encontró el archivo en {input_path}")
        return

    df = pd.read_csv(input_path)
    initial_count = len(df)
    
    cols_to_convert = ['temperature', 'velocity', 'altitude', 'signal_strength']
    for col in cols_to_convert:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna(subset=cols_to_convert)
    df = df[df['altitude'] >= 0]
    
    print(f"Input file: {input_path}")
    print(f"Records loaded: {initial_count}")
    print(f"Records accepted: {len(df)}")
    print(f"Records rejected: {initial_count - len(df)}")

    #TASK 2
    print("\n=== ML Input Preparation: Normalization ===")
    for col in cols_to_convert:
        col_min = df[col].min()
        col_max = df[col].max()
        if col_max - col_min != 0:
            df[col] = (df[col] - col_min) / (col_max - col_min)
        else:
            df[col] = 0.0
    print("Normalization completed successfully.")
    print("All selected numerical features are in range [0,1].")

    #TASK 3
    print("\n=== ML Input Preparation: Derived Features ===")
    df['temperature_velocity_interaction'] = df['temperature'] * df['velocity']
    df['altitude_signal_ratio'] = df['altitude'] / (df['signal_strength'] + 0.0001)
    
    print("New features added:")
    print("- temperature_velocity_interaction")
    print("- altitude_signal_ratio")

    #TASK 4
    print("\n=== ML Input Preparation: Temporal Features ===")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour_normalized'] = df['timestamp'].dt.hour / 24.0
    print("New feature added:")
    print("- hour_normalized")

    #TASK 5
    print("\n=== ML Input Preparation: Feature Selection ===")
    selected_features = [
        'temperature', 'velocity', 'altitude', 'signal_strength', 
        'temperature_velocity_interaction', 'altitude_signal_ratio', 'hour_normalized'
    ]
    df_features = df[selected_features]
    print("Selected features:")
    for feature in selected_features:
        print(f"- {feature}")

    #TASK 6
    print("\n=== ML Input Preparation: Saving Outputs ===")
    df_labels = df[['anomaly_flag']]
    
    df_features.to_csv(output_features_path, index=False)
    df_labels.to_csv(output_labels_path, index=False)
    
    print(f"Saved file: {output_features_path}")
    print(f"Saved file: {output_labels_path}")
    print(f"Number of records: {len(df_features)}")
    print(f"Number of features: {len(selected_features)}")
    print(f"Example label record: {{'anomaly_flag': '{df_labels.iloc[0]['anomaly_flag']}'}}")

if __name__ == "__main__":
    prepare_ml_input()