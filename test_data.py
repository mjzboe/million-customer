import pandas as pd
import os

# 测试文件编码
def test_file_encoding(file_path):
    print(f"Testing file: {file_path}")
    encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'utf-8-sig']
    
    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding, nrows=5)
            print(f"Success with encoding: {encoding}")
            print(f"Columns: {df.columns.tolist()}")
            print(f"First 5 rows:\n{df.head()}")
            print("\n" + "="*50 + "\n")
            return encoding
        except Exception as e:
            print(f"Failed with encoding {encoding}: {e}")
    
    return None

# 测试数据处理
def test_data_processing():
    base_file = 'customer_base.csv'
    behavior_file = 'customer_behavior_assets.csv'
    
    print("Testing customer_base.csv...")
    base_encoding = test_file_encoding(base_file)
    
    print("\nTesting customer_behavior_assets.csv...")
    behavior_encoding = test_file_encoding(behavior_file)
    
    if base_encoding and behavior_encoding:
        print("\nTrying to merge dataframes...")
        try:
            base_df = pd.read_csv(base_file, encoding=base_encoding)
            behavior_df = pd.read_csv(behavior_file, encoding=behavior_encoding)
            
            print(f"Base dataframe shape: {base_df.shape}")
            print(f"Behavior dataframe shape: {behavior_df.shape}")
            
            # 合并数据
            merged_df = pd.merge(
                behavior_df,
                base_df,
                on='customer_id',
                how='left'
            )
            
            print(f"Merged dataframe shape: {merged_df.shape}")
            print(f"Merged dataframe columns: {merged_df.columns.tolist()}")
            
            # 测试一些统计
            print("\nTesting statistics...")
            total_customers = len(merged_df['customer_id'].unique())
            print(f"Total unique customers: {total_customers}")
            
            if 'asset_level' in merged_df.columns:
                asset_counts = merged_df['asset_level'].value_counts()
                print(f"\nAsset level distribution:\n{asset_counts}")
            
            if 'age' in merged_df.columns:
                print(f"\nAge statistics:")
                print(f"Min age: {merged_df['age'].min()}")
                print(f"Max age: {merged_df['age'].max()}")
                print(f"Average age: {merged_df['age'].mean():.2f}")
            
            print("\nData processing test completed successfully!")
            
        except Exception as e:
            print(f"Error during data processing: {e}")
            import traceback
            traceback.print_exc()

if __name__ == '__main__':
    test_data_processing()
