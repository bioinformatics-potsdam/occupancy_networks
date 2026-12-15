import os
import random
import numpy as np
import re


def sort_key(s):
    parts = list(map(int, re.findall(r'\d+', s)))
    g = parts[0]
    r = parts[1]
    i = parts[-2]
    j = parts[-1]
    return (g, r, i, j)

# Write to .lst files
def write_lst(path, entries):
    with open(path, 'w') as f:
        for entry in entries:
            f.write(f'{entry}\n')

##############################################################

seeds = np.arange(10)

for seed in seeds:

    # Path to your dataset root directory
    path = '/work/masoomy/Apps/occupancy_networks/data/DIRECTION/air'

    # Get list of all object folders
    samples = [f for f in os.listdir(path) if os.path.isdir(os.path.join(path, f))]
    samples = sorted(samples, key=sort_key)

    n_samples = len(samples)
    print('n_samples:', n_samples)

    '''
    ### random split

    random.shuffle(samples)

    n_total = len(samples)
    n_train = int(0.85 * n_total)
    n_val = int(0.05 * n_total)
    n_test = n_total - n_train - n_val

    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]
    '''
    ##############################################################

    ### genotype-based split
    '''
    ### deterministic genotypes
    n_total = len(samples)

    train_val_samples = []
    for sample in samples:
        genotype = int(sample.split('_')[0])
        if genotype < 165:
            train_val_samples.append(sample)

    n_train_val = len(train_val_samples)
    n_train = int(0.8 * n_train_val)
    train_samples = np.random.choice(train_val_samples, size=n_train, replace=False)

    val_samples = list(set(train_val_samples) - set(train_samples))
    n_val = len(val_samples)

    test_samples = list(set(samples) - set(train_val_samples))
    n_test = len(test_samples)
    '''

    ### random genotypes
    #genotypes = [f.split('_')[0] for f in samples]
    #genotypes = list(set(genotypes))

    genotypes = np.loadtxt('/work/masoomy/Apps/occupancy_networks/data/DIRECTION/air/intersected_genotypes.txt').astype(int)

    n_genotypes = len(genotypes)
    print('n_genotypes:', n_genotypes)

    test_genotypes = np.random.choice(genotypes, size=int(0.2*len(genotypes)), replace=False)
    train_val_genotypes = list(set(genotypes) - set(test_genotypes))
    val_genotypes = np.random.choice(train_val_genotypes, size=int(0.1*len(train_val_genotypes)), replace=False)
    train_genotypes = list(set(train_val_genotypes) - set(val_genotypes))

    n_train_genotypes = len(train_genotypes)
    n_val_genotypes = len(val_genotypes)
    n_test_genotypes = len(test_genotypes)

    print('n_train_genotypes:', n_train_genotypes)
    print('n_val_genotypes:', n_val_genotypes)
    print('n_test_genotypes:', n_test_genotypes)

    train_samples = []
    val_samples = []
    test_samples = []

    for sample in samples:

        genotype = int(sample.split('_')[0])

        if genotype in train_genotypes:
            train_samples.append(sample)
        elif genotype in val_genotypes:
            val_samples.append(sample)
        elif genotype in test_genotypes:
            test_samples.append(sample)


    ############################################################

    n_train = len(train_samples)
    n_val = len(val_samples)
    n_test = len(test_samples)

    print('n_samples:', n_train+n_val+n_test)

    ############################################################

    out_dir = path  # or a specific path where config expects .lst files
    write_lst(os.path.join(out_dir, str(seed)+'_train.lst'), train_samples)
    write_lst(os.path.join(out_dir, str(seed)+'_val.lst'), val_samples)
    write_lst(os.path.join(out_dir, str(seed)+'_test.lst'), test_samples)

    print(f'{len(train_samples)} train, {len(val_samples)} val, {len(test_samples)} test')


print('done.')
