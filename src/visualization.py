"""
Visualization Module - Using Matplotlib and Seaborn
This module contains functions for data visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def set_style():
    """Set default plotting style"""
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 10


def plot_distribution(data, labels=None, title="Distribution", xlabel="Value", 
                      bins=30, figsize=(10, 6)):
    """
    Plot histogram for data distribution
    
    Parameters:
    -----------
    data : ndarray or list of ndarrays
        Data to plot
    labels : list
        Labels for each dataset
    title : str
        Plot title
    xlabel : str
        X-axis label
    bins : int
        Number of bins
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    if isinstance(data, list):
        for i, d in enumerate(data):
            label = labels[i] if labels else f"Data {i}"
            plt.hist(d, bins=bins, alpha=0.6, label=label)
        plt.legend()
    else:
        plt.hist(data, bins=bins, alpha=0.7, color='steelblue')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_bar_chart(categories, values, title="Bar Chart", xlabel="Category", 
                   ylabel="Count", figsize=(10, 6), rotation=45):
    """
    Plot bar chart
    
    Parameters:
    -----------
    categories : list
        Category names
    values : ndarray
        Values for each category
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    figsize : tuple
        Figure size
    rotation : int
        X-axis label rotation
    """
    plt.figure(figsize=figsize)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(categories)))
    bars = plt.bar(categories, values, color=colors, alpha=0.8)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=9)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(rotation=rotation, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    return plt.gcf()


def plot_pie_chart(labels, values, title="Pie Chart", figsize=(8, 8)):
    """
    Plot pie chart
    
    Parameters:
    -----------
    labels : list
        Category labels
    values : ndarray
        Values for each category
    title : str
        Plot title
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    explode = [0.05] * len(labels)  # Explode all slices slightly
    
    plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90,
            colors=colors, explode=explode, shadow=True)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    
    return plt.gcf()


def plot_scatter(x, y, title="Scatter Plot", xlabel="X", ylabel="Y", 
                 figsize=(10, 6), color=None):
    """
    Plot scatter plot
    
    Parameters:
    -----------
    x : ndarray
        X-axis data
    y : ndarray
        Y-axis data
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    figsize : tuple
        Figure size
    color : ndarray
        Color for each point
    """
    plt.figure(figsize=figsize)
    
    if color is not None:
        scatter = plt.scatter(x, y, c=color, cmap='viridis', alpha=0.6, s=50)
        plt.colorbar(scatter, label='Value')
    else:
        plt.scatter(x, y, alpha=0.6, s=50, color='steelblue')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_heatmap(data, xticklabels=None, yticklabels=None, title="Heatmap",
                 figsize=(10, 8), cmap='coolwarm', annot=True, fmt='.2f'):
    """
    Plot heatmap (useful for correlation matrices)
    
    Parameters:
    -----------
    data : ndarray
        2D data to plot
    xticklabels : list
        X-axis labels
    yticklabels : list
        Y-axis labels
    title : str
        Plot title
    figsize : tuple
        Figure size
    cmap : str
        Color map
    annot : bool
        Whether to annotate cells
    fmt : str
        Format for annotations
    """
    plt.figure(figsize=figsize)
    
    sns.heatmap(data, annot=annot, fmt=fmt, cmap=cmap, 
                xticklabels=xticklabels, yticklabels=yticklabels,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    return plt.gcf()


def plot_box_plot(data, labels=None, title="Box Plot", ylabel="Value", 
                  figsize=(10, 6)):
    """
    Plot box plot
    
    Parameters:
    -----------
    data : list of ndarrays
        Data to plot
    labels : list
        Labels for each dataset
    title : str
        Plot title
    ylabel : str
        Y-axis label
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    bp = plt.boxplot(data, labels=labels, patch_artist=True,
                     showmeans=True, meanline=True)
    
    # Color the boxes
    colors = plt.cm.Set3(np.linspace(0, 1, len(data)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    return plt.gcf()


def plot_line_chart(x, y, title="Line Chart", xlabel="X", ylabel="Y",
                    labels=None, figsize=(10, 6)):
    """
    Plot line chart
    
    Parameters:
    -----------
    x : ndarray or list of ndarrays
        X-axis data
    y : ndarray or list of ndarrays
        Y-axis data
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    labels : list
        Labels for each line
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    if isinstance(y, list):
        for i, y_data in enumerate(y):
            label = labels[i] if labels else f"Line {i}"
            x_data = x[i] if isinstance(x, list) else x
            plt.plot(x_data, y_data, marker='o', label=label, linewidth=2)
        plt.legend()
    else:
        plt.plot(x, y, marker='o', linewidth=2, color='steelblue')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_count_plot(data, title="Count Plot", xlabel="Category", 
                    figsize=(10, 6), rotation=45):
    """
    Plot count plot for categorical data
    
    Parameters:
    -----------
    data : ndarray
        Categorical data
    title : str
        Plot title
    xlabel : str
        X-axis label
    figsize : tuple
        Figure size
    rotation : int
        X-axis label rotation
    """
    unique, counts = np.unique(data, return_counts=True)
    
    return plot_bar_chart(unique, counts, title=title, xlabel=xlabel,
                         ylabel="Count", figsize=figsize, rotation=rotation)


def plot_confusion_matrix(cm, classes, title='Confusion Matrix', 
                          figsize=(8, 6), cmap='Blues'):
    """
    Plot confusion matrix
    
    Parameters:
    -----------
    cm : ndarray
        Confusion matrix
    classes : list
        Class labels
    title : str
        Plot title
    figsize : tuple
        Figure size
    cmap : str
        Color map
    """
    plt.figure(figsize=figsize)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=classes, yticklabels=classes,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    return plt.gcf()


def plot_roc_curve(fpr, tpr, auc_score, title='ROC Curve', figsize=(8, 6)):
    """
    Plot ROC curve
    
    Parameters:
    -----------
    fpr : ndarray
        False positive rate
    tpr : ndarray
        True positive rate
    auc_score : float
        AUC score
    title : str
        Plot title
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_learning_curve(train_scores, val_scores, title='Learning Curve',
                        xlabel='Iteration', ylabel='Score', figsize=(10, 6)):
    """
    Plot learning curve
    
    Parameters:
    -----------
    train_scores : ndarray
        Training scores
    val_scores : ndarray
        Validation scores
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    iterations = np.arange(1, len(train_scores) + 1)
    
    plt.plot(iterations, train_scores, marker='o', label='Training Score',
             linewidth=2, color='blue')
    plt.plot(iterations, val_scores, marker='s', label='Validation Score',
             linewidth=2, color='red')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_feature_importance(feature_names, importances, title='Feature Importance',
                            top_n=20, figsize=(10, 8)):
    """
    Plot feature importance
    
    Parameters:
    -----------
    feature_names : list
        Feature names
    importances : ndarray
        Feature importance scores
    title : str
        Plot title
    top_n : int
        Number of top features to show
    figsize : tuple
        Figure size
    """
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=figsize)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    bars = plt.barh(range(len(indices)), importances[indices], color=colors, alpha=0.8)
    
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    return plt.gcf()


def plot_multiple_distributions(data_dict, title="Multiple Distributions",
                                 xlabel="Value", bins=30, figsize=(12, 8)):
    """
    Plot multiple distributions in subplots
    
    Parameters:
    -----------
    data_dict : dict
        Dictionary with keys as labels and values as data arrays
    title : str
        Overall plot title
    xlabel : str
        X-axis label
    bins : int
        Number of bins
    figsize : tuple
        Figure size
    """
    n_plots = len(data_dict)
    n_cols = 3
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_plots > 1 else [axes]
    
    for idx, (label, data) in enumerate(data_dict.items()):
        axes[idx].hist(data, bins=bins, alpha=0.7, color='steelblue')
        axes[idx].set_title(label, fontsize=11, fontweight='bold')
        axes[idx].set_xlabel(xlabel, fontsize=10)
        axes[idx].set_ylabel('Frequency', fontsize=10)
        axes[idx].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    return fig
