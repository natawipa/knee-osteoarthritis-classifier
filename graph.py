import os
import matplotlib.pyplot as plt
import numpy as np

def count_images_by_dataset_and_grade(base_path):
    """Count images in each grade folder for each dataset split"""
    dataset_folders = ['auto_test', 'test', 'train', 'val']
    all_counts = {}
    
    for dataset_folder in dataset_folders:
        dataset_path = os.path.join(base_path, dataset_folder)
        grade_counts = {}
        
        if os.path.exists(dataset_path):
            # Count images in each grade subfolder
            for grade in range(5):  # grades 0-4
                grade_folder = os.path.join(dataset_path, str(grade))
                if os.path.exists(grade_folder):
                    # Count PNG files in this grade folder
                    image_files = [f for f in os.listdir(grade_folder) if f.lower().endswith('.png')]
                    grade_counts[grade] = len(image_files)
                else:
                    grade_counts[grade] = 0
        else:
            # If dataset folder doesn't exist, set all grades to 0
            for grade in range(5):
                grade_counts[grade] = 0
        
        all_counts[dataset_folder] = grade_counts
    
    return all_counts

def create_bar_graph(all_counts):
    """Create and display a grouped bar graph of image counts by dataset and grade"""
    datasets = list(all_counts.keys())
    grades = [0, 1, 2, 3, 4]
    
    # Prepare data for grouped bar chart
    x = np.arange(len(grades))  # label locations
    width = 0.2  # width of the bars
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    # Create bars for each dataset
    for i, dataset in enumerate(datasets):
        counts = [all_counts[dataset][grade] for grade in grades]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, counts, width, label=dataset, 
                     color=colors[i], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Add value labels on top of bars
        for bar, count in zip(bars, counts):
            if count > 0:  # Only show label if count > 0
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                       str(count), ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Customize the plot
    ax.set_title('Number of Images per Subdirectory by Dataset Split', fontsize=16, fontweight='bold')
    ax.set_xlabel('Grade (0-4)', fontsize=12)
    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Grade {grade}' for grade in grades])
    ax.legend(title='Dataset Split', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add grid for better readability
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return datasets, all_counts

def main():
    # Base path to the dataset
    base_path = '/Users/natawipa/Downloads/archive'
    
    print("Counting images in each subdirectory by dataset split...")
    all_counts = count_images_by_dataset_and_grade(base_path)
    
    # Print the detailed results
    print("\nImage counts per subdirectory:")
    print("=" * 50)
    
    dataset_totals = {}
    grand_total = 0
    
    for dataset in ['auto_test', 'test', 'train', 'val']:
        print(f"\n{dataset.upper()}:")
        print("-" * 20)
        dataset_total = 0
        
        for grade in range(5):
            count = all_counts[dataset][grade]
            print(f"  Grade {grade}: {count:,} images")
            dataset_total += count
            grand_total += count
        
        dataset_totals[dataset] = dataset_total
        print(f"  Subtotal: {dataset_total:,} images")
    
    print("\n" + "=" * 50)
    print("DATASET TOTALS:")
    for dataset, total in dataset_totals.items():
        print(f"{dataset}: {total:,} images")
    print(f"\nGRAND TOTAL: {grand_total:,} images")
    print("=" * 50)
    
    # Create and display the grouped bar graph
    print("\nCreating grouped bar graph...")
    create_bar_graph(all_counts)

if __name__ == "__main__":
    main()