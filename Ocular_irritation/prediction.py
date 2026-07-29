import argparse
from pathlib import Path
from featurizers.descriptors import DescriptorGenerator
import pandas as pd
import pickle

def predict(file_path):
    df = pd.read_csv(file_path)
    descriptors = DescriptorGenerator().generate_mordred(df["SMILES"].to_list())
    
    with open("results/final_model/final_TabPFN_Mordred.pkl", "rb") as f:
        model = pickle.load(f)
    with open("results/final_model/final_columns_to_keep.pkl", "rb") as f:
        columns_to_keep = pickle.load(f)
    with open ("results/final_model/final_MinMaxScaler.pkl", "rb") as f:
        scaler = pickle.load(f)
        
    X = pd.DataFrame(descriptors).reindex(columns=columns_to_keep).values
    X = scaler.transform(X)
    df['prediction'] = model.predict(X)
    
    return(df)
    
def main():
    # Initialize the argument parser
    parser = argparse.ArgumentParser(description="Process a file path from CLI.")
    
    # Add an argument for the file path
    parser.add_argument("-f", "--file", type=str, required=True, help="Path to the input file")
    
    # Parse the incoming arguments
    args = parser.parse_args()
    
    # Convert string input into a Path object
    file_path = Path(args.file)
    
    # Verify if the file actually exists
    if file_path.exists():
        print(f"Input file: {file_path.resolve()}")
        df_prediction = predict(file_path)
        df_prediction.to_csv("results/final_model/prediction.csv", index=False)
        print("The prediction is saved at 'results/final_model/prediction.csv'.")
    else:
        print(f"Error: The file '{file_path}' does not exist.")

if __name__ == "__main__":
    main()
