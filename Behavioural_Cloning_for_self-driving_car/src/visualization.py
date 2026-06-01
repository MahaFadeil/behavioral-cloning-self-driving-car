#visualize steering distribution in histogram
hist, _ = np.histogram(data['steering'], (num_bins))

plt.bar(center, hist, width=0.05)

plt.plot((np.min(data['steering']), np.max(data['steering'])), (samples_per_bin, samples_per_bin))

#------------------------------------------------------------------------------------------------------------

#visualize some random agumedted images
# Plotting 10 images in it's original and augmented form
ncol = 2

nrow = 5

fig, axs = plt.subplots(nrow, ncol, figsize=(15, 20))

fig.tight_layout()

for i in range(5):

  random_index = random.randint(0, len(train_image_paths) - 1)

  random_image_path = train_image_paths[random_index]
  random_steering = train_steerings[random_index]

  augmented_image, augmented_steering = random_augment(random_image_path, random_steering)
  original_image = mpimg.imread(random_image_path) # Load the original image

  axs[i][0].imshow(original_image) # Display the original image data

  axs[i][0].set_title("Original Image")

  axs[i][1].imshow(augmented_image)

  axs[i][1].set_title("Augmented Image")
 
 
#------------------------------------------------------------------------------------------------------------------

# Plotting the difference between training and validation image
fig, axs = plt.subplots(1, 2, figsize=(15, 10))
fig.tight_layout()

axs[0].imshow(x_train_gen[0])
axs[0].set_title('Training Image (Augmented and Preprocessed)')

axs[1].imshow(x_valid_gen[0])
axs[1].set_title('Validation Image (Preprocessed)')

#------------------------------------------------------------------------------------------------------------------

# Loss curve
plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.legend(['training', 'validation'])

plt.title('Loss')

plt.xlabel('Epoch')