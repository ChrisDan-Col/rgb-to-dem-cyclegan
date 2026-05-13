import os
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from osgeo import gdal, gdalconst
import torch

def load_in_images(path):
  extensionsToCheck = ['.png', '.jpg', '.jpeg', '.tif', '.tiff']
  cont = 0
  li = []
  meta = []
  in_list = list()
  # enumerate filenames in directory, assume all are images
  if os.path.isdir(path):
    li = os.listdir(path) # dir is your directory path
  elif os.path.isfile(path):
    li = [path]
  number_files = len(li)
  for filename in li:
    if any(ext in filename for ext in extensionsToCheck) :
      cont += 1
      
      if os.path.isdir(path):
        file_n = os.path.join(path, filename)
      elif os.path.isfile(path):
        file_n = filename

      img = Image.open(file_n)
      rgb_im = img.convert('RGB')

      '''
      original_w, original_h = width, height = img.size
      if width % 256 != 0:
        while width % 256 != 0:
          width += 1
      if height % 256 != 0:
        while height % 256 != 0:
          height += 1
      else:
        original_w = None
        original_h = None
        
      rgb_im = rgb_im.resize((width, height))
      pixels = np.asarray(rgb_im)
      pixels = pixels.reshape((pixels.shape[0], pixels.shape[1], 3))
      '''

      im_arr_1 = np.transpose(np.array(rgb_im), (2, 0, 1))
      im_arr_1[im_arr_1 < 0] = 0
      pixels = torch.from_numpy(im_arr_1).float()
      pixels = pixels.type(torch.Tensor)

      tif_with = gdal.Open(file_n, gdalconst.GA_ReadOnly)
      transform = tif_with.GetGeoTransform()
      projection = tif_with.GetProjection()
      #print('projection', projection)
      meta.append([transform, projection])
      tif_with_RPCs = None
      
      in_list.append(pixels)

      del(tif_with_RPCs)
      #print(cont)
  
  return in_list, meta, li #, original_w, original_h



def batchCouple(iterable_A, iterable_B, n=1):
  l = len(iterable_A)
  for ndx in range(0, l, n):
    yield iterable_A[ndx:min(ndx + n, l)], iterable_B[ndx:min(ndx + n, l)]

def batch(iterable_A, n=1):
  l = len(iterable_A)
  for ndx in range(0, l, n):
    yield iterable_A[ndx:min(ndx + n, l)]

def generate_images(model, test_input, total, path, original_w=None, original_h=None, names=None, meta=None, tar=None, device='cpu'):
  # the training=True is intentional here since
  # we want the batch statistics while running the model
  # on the test dataset. If we use training=False, we will get
  # the accumulated statistics learned from the training dataset
  # (which we don't want)
  # get batch size data
  x = torch.stack(test_input)

  
  A_imgs = 2 * ((x - 0) / (255 - 0)) - 1
  real_A = A_imgs.to(device)

  predictions = model(real_A)
  pre = ['input', 'prediction', 'target']
  dirs = ['/inputs/', '/predictions/', '/targets/']

  real_image_A = real_A[0].cpu().detach().numpy()
  real_image_A = np.transpose(real_image_A, (1, 2, 0))
  prediction = predictions[0].cpu().detach().numpy()
  prediction = np.transpose(prediction, (1, 2, 0))

  plt.figure(figsize=(15,15))
  if(tar is not None):
    tar_image = tar[0].cpu().detach().numpy()
    tar_image = np.transpose(tar_image, (1, 2, 0))
    display_list = [real_image_A, prediction, tar_image]
    title = ['Input Image', 'Predicted Image', 'Ground Truth']
  else:
    display_list = [real_image_A, prediction]
    title = ['Input Image', 'Predicted Image']
  for i in range(len(title)):
    plt.subplot(1, 3, i+1)
    plt.title(title[i])
    # getting the pixel values between [0, 1] to plot it.
    if(display_list[i].shape[2] == 1):
      plt.imshow(display_list[i][:, :, 0]*0.5 + 0.5, cmap='gray')
        
      if names is None:
        DEM_name = path + dirs[i] + pre[i] + str(total) + ".tiff"
      else:
        _base = os.path.splitext(os.path.basename(names[total]))[0]
        DEM_name = os.path.join(path, _base, 'DEM_from_' + _base + '.tiff')
        
      arr = display_list[i][:, :, 0]*0.5 + 0.5
      arr = np.array(5775 * arr, dtype=np.uint16)
        
      #print(arr.shape)
      #plt.imsave(DEM_name, arr, cmap='gray')
      cv2.imwrite(DEM_name, arr)
        
      #to_resize = cv2.imread(DEM_name, -1)
      #print(np.max(to_resize),'shape',to_resize.shape)
        
      #if original_w is not None:
        #to_resize = cv2.resize(to_resize, (original_w, original_h), interpolation= cv2.INTER_AREA)
          
        #to_resize = Image.open(DEM_name)
        #resized = to_resize.resize((original_w, original_h), Image.ANTIALIAS)
          
          
        #os.chmod(DEM_name, 0o777)
        #os.remove(DEM_name)
        #os.chmod(DEM_name.split('.')[0] + '._geo.tiff', 0o777)
        #os.remove(DEM_name.split('.')[0] + '._geo.tiff') 
          
          
      #gray = cv2.cvtColor(to_resize, cv2.COLOR_BGR2GRAY)
      #cv2.imwrite(DEM_name.split('.')[0] + '_realSize.tiff', to_resize.astype(np.uint16))
      #cv2.imwrite(DEM_name.split('.')[0] + '_geolocated.tiff', to_resize.astype(np.uint16))
        
      #resized.convert('L').save(DEM_name.split('.')[0] + '_realSize.tiff', quality=100, subsampling=0)
      #resized.convert('L').save(DEM_name.split('.')[0] + '_geolocated.tiff', quality=100, subsampling=0)
        
      #print(meta[total])
      if meta is not None:
          
        #tif_without = gdal.Open(DEM_name.split('.')[0] + '_geolocated.tiff', gdal.GA_Update)
        tif_without = gdal.Open(DEM_name, gdal.GA_Update)
          
        tif_without.SetProjection(meta[total][1])
        tif_without.SetGeoTransform(meta[total][0])
          
        tif_without = None
          
    else:
      dl = display_list[i] * 0.5 + 0.5
      dl = np.array(dl)#, dtype=np.uint8)
      dl = np.array(255*dl, dtype=np.uint8)
        
      if names is None:
        sat_name = path + dirs[i] + pre[i] + str(total) + ".tiff"
      else:
        _base = os.path.splitext(os.path.basename(names[total]))[0]
        sat_name = os.path.join(path, _base, _base + '.tiff')
      
      plt.imshow(dl)
      plt.imsave(sat_name, dl) 

      to_resize = cv2.imread(sat_name)
      #print(np.max(to_resize),'shape',to_resize.shape)
      #if original_w is not None:
        
        #to_resize = cv2.resize(to_resize, (original_w, original_h), interpolation= cv2.INTER_AREA)

        #to_resize = Image.open(sat_name)
        #resized = to_resize.resize((original_w, original_h), Image.ANTIALIAS)
        #print(sat_name)
        
        
        #os.chmod(sat_name, 0o777)
        #os.remove(sat_name)
        #os.chmod(sat_name.split('.')[0] + '_geo.tiff', 0o777) 
        #os.remove(sat_name.split('.')[0] + '_geo.tiff')
        
        
      #cv2.imwrite(sat_name.split('.')[0] + '_realSize.tiff', to_resize)
      #cv2.imwrite(sat_name.split('.')[0] + '_geolocated.tiff', to_resize)

      #resized.save(sat_name.split('.')[0] + '_realSize.tiff', quality=100, subsampling=0)
      #resized.save(sat_name.split('.')[0] + '_geolocated.tiff', quality=100, subsampling=0)


      if meta is not None:
        tif_without_sat = gdal.Open(sat_name, gdal.GA_Update)

        tif_without_sat.SetProjection(meta[total][1])
        tif_without_sat.SetGeoTransform(meta[total][0])

        tif_without_sat = None


    plt.axis('off')
  plt.show()