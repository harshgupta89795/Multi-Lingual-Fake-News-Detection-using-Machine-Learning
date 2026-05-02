"""
Dataset Analysis Script
Visualize and analyze the generated fake news datasets
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def analyze_dataset(csv_path, language_name):
    """Analyze a single dataset"""
    print(f"\n{'='*60}")
    print(f"Analyzing {language_name} Dataset")
    print('='*60)
    
    # Load dataset
    df = pd.read_csv(csv_path)
    print(f"\n📊 Dataset Overview:")
    print(f"Total samples: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Class distribution
    print(f"\n📈 Class Distribution:")
    class_counts = df['label'].value_counts()
    print(f"Real news (0): {class_counts[0]} ({class_counts[0]/len(df)*100:.1f}%)")
    print(f"Fake news (1): {class_counts[1]} ({class_counts[1]/len(df)*100:.1f}%)")
    
    # Text length statistics
    df['text_length'] = df['text'].apply(len)
    df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
    
    print(f"\n📝 Text Statistics:")
    print(f"Average text length: {df['text_length'].mean():.1f} characters")
    print(f"Average word count: {df['word_count'].mean():.1f} words")
    print(f"Min words: {df['word_count'].min()}")
    print(f"Max words: {df['word_count'].max()}")
    
    # Text length by class
    print(f"\n📏 Text Length by Class:")
    for label in [0, 1]:
        label_name = "Real" if label == 0 else "Fake"
        subset = df[df['label'] == label]
        print(f"{label_name} news - Avg length: {subset['text_length'].mean():.1f} chars, "
              f"Avg words: {subset['word_count'].mean():.1f}")
    
    # Sample texts
    print(f"\n📄 Sample Real News:")
    real_samples = df[df['label'] == 0].sample(3, random_state=42)
    for i, text in enumerate(real_samples['text'].values, 1):
        print(f"{i}. {text[:100]}...")
    
    print(f"\n⚠️  Sample Fake News:")
    fake_samples = df[df['label'] == 1].sample(3, random_state=42)
    for i, text in enumerate(fake_samples['text'].values, 1):
        print(f"{i}. {text[:100]}...")
    
    return df

def create_visualizations(df_english, df_hindi):
    """Create visualization plots"""
    print(f"\n{'='*60}")
    print("Creating Visualizations")
    print('='*60)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Class distribution
    ax1 = plt.subplot(2, 3, 1)
    labels = ['Real', 'Fake']
    english_counts = df_english['label'].value_counts().sort_index()
    ax1.bar(labels, english_counts.values, color=['#2ecc71', '#e74c3c'])
    ax1.set_title('English Dataset - Class Distribution', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Count')
    for i, v in enumerate(english_counts.values):
        ax1.text(i, v + 200, str(v), ha='center', va='bottom', fontweight='bold')
    
    ax2 = plt.subplot(2, 3, 2)
    hindi_counts = df_hindi['label'].value_counts().sort_index()
    ax2.bar(labels, hindi_counts.values, color=['#2ecc71', '#e74c3c'])
    ax2.set_title('Hindi Dataset - Class Distribution', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count')
    for i, v in enumerate(hindi_counts.values):
        ax2.text(i, v + 200, str(v), ha='center', va='bottom', fontweight='bold')
    
    # 2. Text length distribution
    ax3 = plt.subplot(2, 3, 3)
    df_english['text_length'] = df_english['text'].apply(len)
    df_hindi['text_length'] = df_hindi['text'].apply(len)
    
    ax3.hist([df_english['text_length'], df_hindi['text_length']], 
             label=['English', 'Hindi'], bins=30, alpha=0.7, color=['#3498db', '#e67e22'])
    ax3.set_title('Text Length Distribution', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Text Length (characters)')
    ax3.set_ylabel('Frequency')
    ax3.legend()
    
    # 3. Word count distribution by class (English)
    ax4 = plt.subplot(2, 3, 4)
    df_english['word_count'] = df_english['text'].apply(lambda x: len(str(x).split()))
    real_english = df_english[df_english['label'] == 0]['word_count']
    fake_english = df_english[df_english['label'] == 1]['word_count']
    
    ax4.hist([real_english, fake_english], bins=25, alpha=0.7, 
             label=['Real', 'Fake'], color=['#2ecc71', '#e74c3c'])
    ax4.set_title('English - Word Count by Class', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Word Count')
    ax4.set_ylabel('Frequency')
    ax4.legend()
    
    # 4. Word count distribution by class (Hindi)
    ax5 = plt.subplot(2, 3, 5)
    df_hindi['word_count'] = df_hindi['text'].apply(lambda x: len(str(x).split()))
    real_hindi = df_hindi[df_hindi['label'] == 0]['word_count']
    fake_hindi = df_hindi[df_hindi['label'] == 1]['word_count']
    
    ax5.hist([real_hindi, fake_hindi], bins=25, alpha=0.7, 
             label=['Real', 'Fake'], color=['#2ecc71', '#e74c3c'])
    ax5.set_title('Hindi - Word Count by Class', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Word Count')
    ax5.set_ylabel('Frequency')
    ax5.legend()
    
    # 5. Combined statistics
    ax6 = plt.subplot(2, 3, 6)
    stats_data = {
        'English\nReal': [df_english[df_english['label']==0]['word_count'].mean()],
        'English\nFake': [df_english[df_english['label']==1]['word_count'].mean()],
        'Hindi\nReal': [df_hindi[df_hindi['label']==0]['word_count'].mean()],
        'Hindi\nFake': [df_hindi[df_hindi['label']==1]['word_count'].mean()],
    }
    x_pos = range(len(stats_data))
    values = [v[0] for v in stats_data.values()]
    colors = ['#2ecc71', '#e74c3c', '#2ecc71', '#e74c3c']
    
    bars = ax6.bar(x_pos, values, color=colors, alpha=0.8)
    ax6.set_title('Average Word Count Comparison', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Average Word Count')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(stats_data.keys())
    
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax6.text(bar.get_x() + bar.get_width()/2, val + 0.5, 
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Visualization saved to: dataset_analysis.png")

def main():
    print("="*60)
    print("Multi-Lingual Fake News Dataset Analysis")
    print("="*60)
    
    try:
        # Analyze English dataset
        df_english = analyze_dataset('english_fake_news_dataset.csv', 'English')
        
        # Analyze Hindi dataset
        df_hindi = analyze_dataset('hindi_fake_news_dataset.csv', 'Hindi')
        
        # Combined statistics
        print(f"\n{'='*60}")
        print("Combined Dataset Statistics")
        print('='*60)
        total_samples = len(df_english) + len(df_hindi)
        print(f"Total samples: {total_samples:,}")
        print(f"English samples: {len(df_english):,} ({len(df_english)/total_samples*100:.1f}%)")
        print(f"Hindi samples: {len(df_hindi):,} ({len(df_hindi)/total_samples*100:.1f}%)")
        print(f"Total real news: {(df_english['label']==0).sum() + (df_hindi['label']==0).sum():,}")
        print(f"Total fake news: {(df_english['label']==1).sum() + (df_hindi['label']==1).sum():,}")
        
        # Create visualizations
        create_visualizations(df_english, df_hindi)
        
        print(f"\n{'='*60}")
        print("Analysis Complete!")
        print('='*60)
        print("\n✅ Dataset analysis completed successfully!")
        print("📊 Check 'dataset_analysis.png' for visualizations")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: Dataset file not found!")
        print(f"Details: {e}")
        print("\nPlease generate the datasets first:")
        print("  python generate_english_dataset.py")
        print("  python generate_hindi_dataset.py")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")

if __name__ == "__main__":
    main()
