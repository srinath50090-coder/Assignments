import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

fraud_detection = pd.read_csv('Ecommerce fraud detection.csv')

#---------------------------------------- Scatter Plot -----------------------------------------------------------

sns.scatterplot(data=fraud_detection,x='avg_amount_user',y='shipping_distance_km',hue='is_fraud')
plt.suptitle('Average Amount vs Shipping Distance by Fraud Status',y=0.94)
plt.show()

"""
*  The above scatter plot indicates that, shipments with a distance greater than 2,500 km are likely 
   to be fraudulent
"""

sns.relplot(data=fraud_detection, x='avg_amount_user', y='shipping_distance_km',col='is_fraud',
            hue='is_fraud', palette='magma', kind='scatter')
plt.suptitle('Average Amount vs Shipping Distance by Fraud Status',y=1.04)
plt.show()

""" *   The above plot suggests that users with an average amount below 1,000 and a shipping distance 
        greater than 2,500 km are very likely to be fraudulent."""

#------------------------------------------- Line Plot ----------------------------------------------------------------

bmw = pd.read_csv('BMW sales data (2010-2024) (1).csv')

sns.lineplot(data=bmw,x='Year',y='Price_USD',hue='Transmission')

#------------------------------------------- Bar Plot ---------------------------------------------------

sns.barplot(data=fraud_detection,x='country',y='is_fraud',hue='channel',palette='magma')
plt.suptitle('Fraudulent Transactions by Country and Channel',y=0.94)
plt.show()

"""
*  The above bar plot indicates that most of the frauds were committed through the web in each country.
"""

#------------------------------------------ Pair Plot --------------------------------------------------

penguins = sns.load_dataset('penguins')

sns.pairplot(penguins, hue='species')
plt.show()

#-------------------------------------------- Cat plot --------------------------------------------------

sns.catplot(data=penguins,x='species',y='bill_length_mm',hue='island')

sns.catplot(data=penguins,x='species',y='bill_depth_mm',hue='island',col='sex',kind='violin')

sns.catplot(data=penguins,x='species',y='flipper_length_mm',hue='island',col='sex',kind='box')

#------------------------------------------- Violin Plot -------------------------------------------------

insurance = pd.read_csv('insurance.csv')

sns.violinplot(data=insurance,x='smoker',y='charges',hue='sex')
plt.suptitle('Insurance Charges by Smoker Status and Gender',y=0.94)
plt.show()

"""
*  This plot shows that smokers are charged more for insurance
*  Most of the non-smokers are charged less than 10,000
"""

#--------------------------------------------- Histogram -----------------------------------------------

sns.histplot(data=insurance,x='charges',hue='smoker',multiple='stack',kde=True)

social_media_addiction = pd.read_csv('Students Social Media Addiction.csv')

g = sns.catplot(data=social_media_addiction,x='Most_Used_Platform',hue='Gender',kind='count')
g.set_xticklabels(rotation=90)

pd.set_option('display.max_columns',None)
ev = pd.read_csv('electric_vehicles_spec_2025.csv.csv')

sns.boxplot(data=ev,x='car_body_type',y='top_speed_kmh',linewidth=1.5,color='lightgreen')
plt.xticks(rotation=90)

"""
* A car's shape significantly affects its speed by influencing aerodynamic drag, so I am comparing 
the car body type to speed in the plot above.
"""

sns.violinplot(data=ev,x='drivetrain',y='top_speed_kmh',color='lightblue',linewidth=1.5)
plt.suptitle('Effect of Drivetrain on Vehicle Top Speed',y=0.94)

"""
*  FWD - Front wheel drive
*  RWD - Rear wheel drive
*  AWD - All wheel drive

*  A car's drivetrain is the group of components that transfers power from the engine to the wheels 
   to make the car move.So it can affect the speed.
"""

#--------------------------------------------- Heat map -------------------------------------------------

ev_corr = ev.select_dtypes(include='number').corr()

plt.figure(figsize=(10,10))
sns.heatmap(data=ev_corr,fmt='.2f',cmap='coolwarm',annot=True,linewidths=0.6,linecolor='black')
plt.suptitle('Correlation Heatmap of EV Dataset',y=0.91)
plt.show()

#---------------------------------------- Joint Plot --------------------------------------------------

sns.jointplot(data=ev,x='acceleration_0_100_s',y='top_speed_kmh',kind='hex',color='lightgreen')

sns.jointplot(data=ev,x='acceleration_0_100_s',y='top_speed_kmh',kind='reg',color='lightblue')

#---------------------------------------- Swarm Plot ---------------------------------------------------

plt.figure(figsize=(15,5))
sns.swarmplot(data=ev,x='car_body_type',y='top_speed_kmh',hue='drivetrain')
plt.suptitle('Top Speed by Car Body Type and Drivetrain',y=0.94)
plt.show()

