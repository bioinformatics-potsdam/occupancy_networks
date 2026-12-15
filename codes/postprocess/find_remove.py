import os
import shutil

directorys_path = '/work/masoomy/Apps/occupancy_networks/data/ShapeNet/02691156/'

directorys = [f for f in os.listdir(directorys_path) if os.path.isdir(os.path.join(directorys_path, f))]

for i, diectoty in enumerate(directorys):

    files_path = directorys_path+diectoty

    names = [f for f in os.listdir(files_path)]

    print(i, names)
    '''
    for name in names:

        if name == 'pointcloud.npz':
            path = files_path+'/'+name
            print(path)
            os.remove(path)

        elif name == 'img_choy2016':
            path = files_path+'/'+name
            print(path)
            shutil.rmtree(path)
    '''
