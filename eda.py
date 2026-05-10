# =============================================
# REAL ESTATE INVESTMENT ADVISOR
# Step 2: Exploratory Data Analysis (EDA)
# =============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ---- Load Data ----
df = pd.read_csv('india_housing_prices.csv')
print("Shape:", df.shape)
print(df.head(3))
print("\nMissing Values:\n", df.isnull().sum())
print("\nData Types:\n", df.dtypes)

# ---- Create output folder ----
import os
os.makedirs('eda_plots', exist_ok=True)

plt.style.use('seaborn-v0_8')

# ============================================
# Q1. Distribution of Property Prices
# ============================================
plt.figure(figsize=(10,5))
plt.hist(df['Price_in_Lakhs'], bins=50, color='steelblue', edgecolor='white')
plt.title('Q1: Distribution of Property Prices (in Lakhs)')
plt.xlabel('Price (Lakhs)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('eda_plots/q1_price_distribution.png')
plt.close()
print("Q1 done")

# ============================================
# Q2. Distribution of Property Sizes
# ============================================
plt.figure(figsize=(10,5))
plt.hist(df['Size_in_SqFt'], bins=50, color='orange', edgecolor='white')
plt.title('Q2: Distribution of Property Sizes (SqFt)')
plt.xlabel('Size (SqFt)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('eda_plots/q2_size_distribution.png')
plt.close()
print("Q2 done")

# ============================================
# Q3. Price per SqFt by Property Type
# ============================================
plt.figure(figsize=(10,5))
df.groupby('Property_Type')['Price_per_SqFt'].mean().sort_values().plot(kind='bar', color='teal')
plt.title('Q3: Avg Price per SqFt by Property Type')
plt.xlabel('Property Type')
plt.ylabel('Price per SqFt')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('eda_plots/q3_price_by_type.png')
plt.close()
print("Q3 done")

# ============================================
# Q4. Property Size vs Price (Scatter)
# ============================================
sample = df.sample(2000, random_state=42)
plt.figure(figsize=(10,5))
plt.scatter(sample['Size_in_SqFt'], sample['Price_in_Lakhs'], alpha=0.4, color='purple')
plt.title('Q4: Size vs Price')
plt.xlabel('Size (SqFt)')
plt.ylabel('Price (Lakhs)')
plt.tight_layout()
plt.savefig('eda_plots/q4_size_vs_price.png')
plt.close()
print("Q4 done")

# ============================================
# Q5. Outliers using Boxplot
# ============================================
fig, axes = plt.subplots(1, 2, figsize=(12,5))
axes[0].boxplot(df['Price_per_SqFt'].dropna())
axes[0].set_title('Q5a: Outliers - Price per SqFt')
axes[1].boxplot(df['Size_in_SqFt'].dropna())
axes[1].set_title('Q5b: Outliers - Size in SqFt')
plt.tight_layout()
plt.savefig('eda_plots/q5_outliers.png')
plt.close()
print("Q5 done")

# ============================================
# Q6. Avg Price per SqFt by State
# ============================================
plt.figure(figsize=(14,6))
df.groupby('State')['Price_per_SqFt'].mean().sort_values(ascending=False).head(15).plot(kind='bar', color='coral')
plt.title('Q6: Avg Price per SqFt by State (Top 15)')
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig('eda_plots/q6_price_by_state.png')
plt.close()
print("Q6 done")

# ============================================
# Q7. Avg Property Price by City
# ============================================
plt.figure(figsize=(14,6))
df.groupby('City')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(15).plot(kind='bar', color='skyblue')
plt.title('Q7: Avg Property Price by City (Top 15)')
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig('eda_plots/q7_price_by_city.png')
plt.close()
print("Q7 done")

# ============================================
# Q8. Median Age of Properties by Locality (Top 10)
# ============================================
plt.figure(figsize=(14,6))
df.groupby('Locality')['Age_of_Property'].median().sort_values(ascending=False).head(10).plot(kind='bar', color='gold')
plt.title('Q8: Median Property Age by Locality (Top 10)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('eda_plots/q8_age_by_locality.png')
plt.close()
print("Q8 done")

# ============================================
# Q9. BHK Distribution across Cities (Top 5)
# ============================================
top5_cities = df['City'].value_counts().head(5).index
df_top5 = df[df['City'].isin(top5_cities)]
plt.figure(figsize=(12,5))
pd.crosstab(df_top5['City'], df_top5['BHK']).plot(kind='bar', stacked=True, figsize=(12,5))
plt.title('Q9: BHK Distribution in Top 5 Cities')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('eda_plots/q9_bhk_by_city.png')
plt.close()
print("Q9 done")

# ============================================
# Q10. Price Trends for Top 5 Expensive Localities
# ============================================
top5_loc = df.groupby('Locality')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(5).index
df_top_loc = df[df['Locality'].isin(top5_loc)]
plt.figure(figsize=(12,5))
df_top_loc.groupby('Locality')['Price_in_Lakhs'].mean().sort_values(ascending=False).plot(kind='bar', color='crimson')
plt.title('Q10: Top 5 Most Expensive Localities')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('eda_plots/q10_top_localities.png')
plt.close()
print("Q10 done")

# ============================================
# Q11. Correlation Heatmap
# ============================================
num_cols = ['BHK','Size_in_SqFt','Price_in_Lakhs','Price_per_SqFt','Floor_No','Total_Floors',
            'Age_of_Property','Nearby_Schools','Nearby_Hospitals']
plt.figure(figsize=(12,8))
sns.heatmap(df[num_cols].corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Q11: Correlation Heatmap of Numeric Features')
plt.tight_layout()
plt.savefig('eda_plots/q11_correlation.png')
plt.close()
print("Q11 done")

# ============================================
# Q12. Nearby Schools vs Price per SqFt
# ============================================
plt.figure(figsize=(10,5))
df.groupby('Nearby_Schools')['Price_per_SqFt'].mean().plot(kind='bar', color='green')
plt.title('Q12: Nearby Schools vs Avg Price per SqFt')
plt.xlabel('Nearby Schools Count')
plt.ylabel('Avg Price per SqFt')
plt.tight_layout()
plt.savefig('eda_plots/q12_schools_vs_price.png')
plt.close()
print("Q12 done")

# ============================================
# Q13. Nearby Hospitals vs Price per SqFt
# ============================================
plt.figure(figsize=(10,5))
df.groupby('Nearby_Hospitals')['Price_per_SqFt'].mean().plot(kind='bar', color='red')
plt.title('Q13: Nearby Hospitals vs Avg Price per SqFt')
plt.xlabel('Nearby Hospitals Count')
plt.ylabel('Avg Price per SqFt')
plt.tight_layout()
plt.savefig('eda_plots/q13_hospitals_vs_price.png')
plt.close()
print("Q13 done")

# ============================================
# Q14. Price by Furnished Status
# ============================================
plt.figure(figsize=(8,5))
df.groupby('Furnished_Status')['Price_in_Lakhs'].mean().plot(kind='bar', color=['#FF6B6B','#4ECDC4','#45B7D1'])
plt.title('Q14: Avg Price by Furnished Status')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/q14_furnished_price.png')
plt.close()
print("Q14 done")

# ============================================
# Q15. Price per SqFt by Facing Direction
# ============================================
plt.figure(figsize=(10,5))
df.groupby('Facing')['Price_per_SqFt'].mean().sort_values(ascending=False).plot(kind='bar', color='navy')
plt.title('Q15: Price per SqFt by Facing Direction')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('eda_plots/q15_facing_price.png')
plt.close()
print("Q15 done")

# ============================================
# Q16. Properties by Owner Type
# ============================================
plt.figure(figsize=(7,5))
df['Owner_Type'].value_counts().plot(kind='bar', color=['#F39C12','#27AE60','#2980B9'])
plt.title('Q16: Properties by Owner Type')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/q16_owner_type.png')
plt.close()
print("Q16 done")

# ============================================
# Q17. Properties by Availability Status
# ============================================
plt.figure(figsize=(7,5))
df['Availability_Status'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['#E74C3C','#2ECC71','#3498DB'])
plt.title('Q17: Properties by Availability Status')
plt.tight_layout()
plt.savefig('eda_plots/q17_availability.png')
plt.close()
print("Q17 done")

# ============================================
# Q18. Parking Space vs Price
# ============================================
plt.figure(figsize=(10,5))
df.groupby('Parking_Space')['Price_in_Lakhs'].mean().plot(kind='bar', color='#8E44AD')
plt.title('Q18: Parking Space vs Avg Price')
plt.xlabel('Parking Spaces')
plt.ylabel('Avg Price (Lakhs)')
plt.tight_layout()
plt.savefig('eda_plots/q18_parking_price.png')
plt.close()
print("Q18 done")

# ============================================
# Q19. Amenities Count vs Price per SqFt
# ============================================
df['Amenities_Count'] = df['Amenities'].apply(lambda x: len(str(x).split(',')) if pd.notna(x) else 0)
plt.figure(figsize=(10,5))
df.groupby('Amenities_Count')['Price_per_SqFt'].mean().plot(kind='bar', color='#16A085')
plt.title('Q19: Number of Amenities vs Avg Price per SqFt')
plt.xlabel('Amenities Count')
plt.ylabel('Avg Price per SqFt')
plt.tight_layout()
plt.savefig('eda_plots/q19_amenities_price.png')
plt.close()
print("Q19 done")

# ============================================
# Q20. Public Transport Accessibility vs Price
# ============================================
plt.figure(figsize=(8,5))
df.groupby('Public_Transport_Accessibility')['Price_per_SqFt'].mean().plot(kind='bar', color=['#E67E22','#1ABC9C','#9B59B6'])
plt.title('Q20: Public Transport Accessibility vs Price per SqFt')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/q20_transport_price.png')
plt.close()
print("Q20 done")

print("\n✅ All 20 EDA plots saved in 'eda_plots/' folder!")
