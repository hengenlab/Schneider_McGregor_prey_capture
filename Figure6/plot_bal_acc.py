import os

from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('Agg')
import statistics

folder = os.path.dirname(os.path.abspath(__file__))

balanced_acc_folder = os.path.join(folder,'balanced_acc')
balanced_accs = {}
balanced_accs_multi = {}

for filename in os.listdir(balanced_acc_folder):
    is_hier = filename.split('.')[0].startswith('hierarchical')
    model = "_".join(filename.split('.')[0].split('_')[0:-1])
    with open(os.path.join(balanced_acc_folder, filename), 'r') as f:
        balanced_acc = float(f.read())
        try: 
            testing_set = int(model[-1])
            balanced_accs_multi[model[:-2]] = balanced_accs_multi.get(model[:-2], []) + [balanced_acc]
        except Exception as e:
            balanced_accs[model] = balanced_acc

# Prepare data from the dictionaries
single_data = [(k, v) for k, v in balanced_accs.items()]
single_data.sort(key=lambda x: x[1], reverse=True)
non_single_data = [(k, sum(v)/len(v), statistics.stdev(v)) for k, v in balanced_accs_multi.items()]
non_single_data.sort(key=lambda x: x[1], reverse=True)

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams.update({'font.family':'Arial'})
plt.figure(figsize=(12, 6))
single_values = [float(d[1]) for d in single_data]
non_single_values = [float(d[1]) for d in non_single_data]
non_single_std = [float(d[2]) for d in non_single_data]
labels = [d[0] for d in single_data + non_single_data]

plt.subplot(1, 2, 1)
plt.bar(range(len(single_values)), single_values, color='b', label='Single Video T/V Set Models')
plt.xticks(range(len(single_values)), [l.strip() for l in labels[:len(single_values)]], rotation=45, ha='right')
plt.ylim(0, 0.8)
plt.title('Single Video T/V Set Models')
plt.xlabel('Model Index')
plt.ylabel('Balanced Accuracy')
plt.tight_layout()

plt.subplot(1, 2, 2)
plt.bar(range(len(non_single_values)), non_single_values, color='b', label='Multi-Video T/V Set Models')
plt.xticks(range(len(non_single_values)), [l.strip() for l in labels[len(single_values):]], rotation=45, ha='right')
plt.errorbar(range(len(non_single_values)), non_single_values, yerr=non_single_std, fmt='none', color='black', capsize=5)
plt.ylim(0, 0.8)
plt.title('Multi-Video T/V Set Models')
plt.xlabel('Model Index')
plt.ylabel('Balanced Accuracy')
plt.tight_layout()

for i, v in enumerate(single_values):
    plt.subplot(1, 2, 1)
    plt.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom')
for i, v in enumerate(non_single_values):
    plt.subplot(1, 2, 2) 
    plt.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom')

plt.savefig(os.path.join(folder,'comparison.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(folder,'comparison.png'), bbox_inches='tight')
plt.close()