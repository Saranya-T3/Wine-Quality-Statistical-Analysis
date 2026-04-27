import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from functools import reduce
from collections import Counter

# 1. FILE HANDLING WITH EXCEPTION
def load_data(file_path):
    try:
        df = pd.read_csv(file_path, sep=';')
        print("File loaded successfully!\n")
        return df
    except FileNotFoundError:
        print("Error: File not found.")
    except PermissionError:
        print("Error: Permission denied.")
    except Exception as e:
        print("Error:", e)

# 2. DATA EXPLORATION
def explore_data(df):
    print("First 10 rows:\n", df.head(10))
    print("\nLast 5 rows:\n", df.tail(5))
    print("\nInfo:\n")
    print(df.info())

    print("\nWines where alcohol > 10 OR quality >= 7:")
    for i in range(len(df)):
        if df.loc[i, 'alcohol'] > 10 or df.loc[i, 'quality'] >= 7:
            print(df.loc[i])

# 3. HANDLE MISSING VALUES
def handle_missing(df):
    print("\nChecking missing values...")
    total_missing = 0
    for col in df.columns:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            print(f"{col}: {missing_count} missing values")
            total_missing += missing_count
            mean_val = df[col].mean()
            df[col].fillna(mean_val, inplace=True)
    print(f"\nTotal missing values handled: {total_missing}")
    print("Missing values handled.\n")
    return df

# 4. CREATE NEW COLUMNS
def create_columns(df):
    df['AcidityIndex'] = df['fixed acidity'] + df['volatile acidity'] - df['citric acid']
    df['Alcohol_pH_Ratio'] = df['alcohol'] / df['pH']
    def sweetness_level(x):
        if x < 2:
            return "Low"
        elif x < 5:
            return "Medium"
        else:
            return "High"
    df['Sweetness_Level'] = df['residual sugar'].apply(sweetness_level)
    return df

# 5. FILTER USING BITWISE OR
def filter_quality(df):
    filtered = df[(df['quality'] > 7) | (df['alcohol'] > 10)]
    print("\nFiltered Data (quality >7 OR alcohol >10):\n", filtered.head())
    return filtered

# 6. AVERAGE QUALITY PER BUCKET
def bucket_acidity(x):
    if x < 6:
        return "Low"
    elif x < 8:
        return "Medium"
    else:
        return "High"

def compute_bucket_avg(df):
    df['AcidityBucket'] = df['fixed acidity'].apply(bucket_acidity)
    grouped = df.groupby('AcidityBucket')['quality'].mean()
    print("\nAverage Quality per Bucket:\n", grouped)

def compute_bucket_avg_functional(df):
    buckets = list(map(bucket_acidity, df['fixed acidity']))
    qualities = df['quality'].tolist()
    bucket_data = {}
    for b, q in zip(buckets, qualities):
        if b not in bucket_data:
            bucket_data[b] = []
        bucket_data[b].append(q)
    print("\nAverage using map() and reduce():")
    for key in bucket_data:
        total = reduce(lambda x, y: x + y, bucket_data[key])
        avg = total / len(bucket_data[key])
        print(f"{key}: {avg}")

# 7. RECURSIVE VARIANCE (ASSIGNMENT-CORRECT + SAFE)
def calculate_variance(arr, n, index=0, sum_val=0, sum_sq=0):
    # Base case
    if index == n:
        mean = sum_val / n
        variance = (sum_sq / n) - (mean ** 2)
        return variance

    # Recursive step
    value = arr[index]
    return calculate_variance(
        arr,
        n,
        index + 1,
        sum_val + value,
        sum_sq + value**2
    )

def recursive_variance(df):
    # Limit size to avoid recursion depth error
    col = df['alcohol'].tolist()[:500]   # safe limit
    n = len(col)
    var = calculate_variance(col, n)
    print("\nRecursive Variance (first 500 rows):", var)
    print("Pandas Variance (full data):", df['alcohol'].var())

# 8. STATISTICS
def statistics(df):
    print("\nSTATISTICAL ANALYSIS")
    for col in df.select_dtypes(include='number').columns:
        data = df[col].tolist()
        data_sorted = sorted(data)
        n = len(data)
        mean = sum(data) / n
        # Median
        if n % 2 == 0:
            median = (data_sorted[n//2 - 1] + data_sorted[n//2]) / 2
        else:
            median = data_sorted[n//2]
        # Mode
        mode = Counter(data).most_common(1)[0][0]
        # Manual Std
        std_manual = (sum((x - mean) ** 2 for x in data) / n) ** 0.5
        print(f"\nColumn: {col}")
        # MANUAL BLOCK
        print("---- Manual Calculation ----")
        print("Mean:", mean)
        print("Median:", median)
        print("Mode:", mode)
        print("Min:", min(data))
        print("Max:", max(data))
        print("Std Dev:", std_manual)

        # PANDAS BLOCK
        print("---- Pandas Calculation ----")
        print("Mean:", df[col].mean())
        print("Median:", df[col].median())
        print("Std Dev:", df[col].std())

def group_by_quality(df):
    quality_dict = {}
    for i in range(len(df)):
        q = df.loc[i, 'quality']
        if q not in quality_dict:
            quality_dict[q] = []
        quality_dict[q].append(df.loc[i, 'alcohol'])
    print("\nGrouped Data (Quality → Alcohol values):")
    for key in sorted(quality_dict):
        print(key, ":", quality_dict[key][:5])
# SET USAGE (QUALITY + ACIDITY COMBINATIONS)
def unique_values(df):
    # Unique quality values
    unique_quality = set(df['quality'])
    # Unique acidity combinations (tuple)
    acidity_combinations = set(
        zip(
            df['fixed acidity'],
            df['volatile acidity'],
            df['citric acid']
        )
    )
    print("\nUnique Quality Ratings:", unique_quality)
    print("Number of unique acidity combinations:", len(acidity_combinations))

# 9. VISUALIZATION
def visualize_data(df):
    # 1. Bar Chart (Avg Quality per Acidity Bucket)
    bucket_avg = df.groupby('AcidityBucket')['quality'].mean()
    plt.figure()
    bucket_avg.plot(kind='bar')
    plt.title("Avg Quality per Acidity Bucket")
    plt.xlabel("Acidity Bucket")
    plt.ylabel("Quality")
    plt.show()

    # 2. Histogram (Alcohol)
    plt.figure()
    plt.hist(df['alcohol'], bins=20)
    plt.title("Alcohol Distribution")
    plt.xlabel("Alcohol")
    plt.ylabel("Frequency")
    plt.show()

    # 3. Scatter Plot (Alcohol vs Quality)
    plt.figure()
    plt.scatter(df['alcohol'], df['quality'])
    plt.title("Alcohol vs Quality")
    plt.xlabel("Alcohol")
    plt.ylabel("Quality")
    plt.show()

    # 4. Heatmap (Correlation Matrix)
    plt.figure()
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.show()

# 10. REPORT GENERATION
def generate_report(df):
    try:
        with open("wine_quality_analysis_report.txt", "w") as f:
            f.write("WINE QUALITY ANALYSIS REPORT\n")
            f.write("="*50 + "\n\n")
            # Dataset overview
            f.write("1. DATASET OVERVIEW\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Records: {len(df)}\n")
            f.write(f"Total Columns: {len(df.columns)}\n\n")

            # Statistical summary
            f.write("2. STATISTICAL SUMMARY\n")
            f.write("-" * 30 + "\n")
            f.write(str(df.describe()))
            f.write("\n\n")

            # High quality wines
            f.write("3. HIGH QUALITY WINES (quality > 7)\n")
            f.write("-" * 30 + "\n")
            f.write(str(df[df['quality'] > 7].head()))
            f.write("\n\n")

            # Unique values
            f.write("4. UNIQUE QUALITY VALUES\n")
            f.write("-" * 30 + "\n")
            f.write(str(set(df['quality'])))
            f.write("\n\n")
        print("\nDetailed report generated successfully!")
    except Exception as e:
        print("Error writing report:", e)

# MAIN
def main():
    file_path = "winequality-red.csv"
    df = load_data(file_path)
    if df is not None:
        explore_data(df)
        df = handle_missing(df)
        df = create_columns(df)
        filter_quality(df)
        compute_bucket_avg(df)
        compute_bucket_avg_functional(df)
        recursive_variance(df)
        statistics(df)
        group_by_quality(df)
        unique_values(df)
        visualize_data(df)
        generate_report(df)

if __name__ == "__main__":
    main()
