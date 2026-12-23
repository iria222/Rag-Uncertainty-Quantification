import json
import argparse
import statistics
import math

def get_nested_value(data, path):
    for key in path.split("."):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data

def main():
    parser = argparse.ArgumentParser(description="Calculate descriptive statistics for a JSON metric.")
    parser.add_argument("input", help="Path to the JSON file")
    parser.add_argument("--metric", help="Metric path")
    
    args = parser.parse_args()
    
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    values = []
    
    for item in data:
        value = get_nested_value(item, args.metric)
        if isinstance(value,(int,float)) and not isinstance(value, bool):
            if math.isfinite(value):
                values.append(value)
                
    if not values:
        print(f"No valid values found for metric: {args.metric}")
        return
    
    modes = statistics.multimode(values)
    
    print(f"\nMetric: {args.metric}")
    print(f"Valid values: {len(values)}")
    print(f"Missing/invalid values: {len(data) - len(values)}")
    print("-" * 40)
    print(f"Maximum: {max(values)}:.6f")
    print(f"Minimum: {min(values)}:.6f")
    print(f"Mean: {statistics.mean(values):.6f}")
    print(f"Median: {statistics.median(values):.6f}")
    
if __name__ == "__main__":
    main()