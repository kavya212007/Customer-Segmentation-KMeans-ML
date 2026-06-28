# Customer Segmentation using K-Means Clustering

## 📌 Project Overview
This project applies the **K-Means Clustering** algorithm to segment mall customers based on their **Annual Income** and **Spending Score**. The objective is to identify distinct customer groups that can help businesses make data-driven marketing decisions.

## 🎯 Objective
- Perform customer segmentation using K-Means Clustering.
- Determine the optimal number of clusters using the Elbow Method and Silhouette Score.
- Visualize customer groups and cluster centroids.
- Analyze the characteristics of each customer segment.

## 📂 Dataset
**Dataset:** Mall Customers Dataset

**Features Used:**
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## 📊 Project Workflow
1. Load the dataset.
2. Select relevant features.
3. Standardize the data.
4. Use the Elbow Method to determine the optimal number of clusters.
5. Evaluate clustering using the Silhouette Score.
6. Apply the K-Means algorithm.
7. Visualize customer segments and cluster centroids.
8. Save the clustered dataset.

## 📈 Results
- Successfully segmented customers into different groups.
- Visualized clusters using scatter plots.
- Identified customer patterns based on income and spending behavior.
- Exported the clustered dataset as `Clustered_Customers.csv`.

## ▶️ How to Run

### Install the required libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run the project
```bash
python kmeans_clustering.py
```

## 📁 Project Structure

```
Customer-Segmentation-KMeans-ML/
│── Mall_Customers.csv
│── kmeans_clustering.py
│── Clustered_Customers.csv
│── README.md
```

## 📷 Output
- Elbow Method Graph
- Silhouette Score Graph
- Customer Segmentation Scatter Plot
- Cluster Summary

## 📚 Learning Outcomes
- Understanding Unsupervised Machine Learning
- K-Means Clustering
- Feature Scaling
- Cluster Evaluation
- Data Visualization

## 👩‍💻 Author
**Kavya Aparala**

GitHub: https://github.com/kavya212007
