# invidia_model_function
def nvidia_model():

  model = Sequential()

  model.add(Convolution2D(24, (5, 5), strides=(2, 2), input_shape=(66, 200, 3), activation='elu'))

  model.add(Convolution2D(36, (5, 5), strides=(2, 2), activation='elu'))

  model.add(Convolution2D(48, (5, 5), strides=(2, 2), activation='elu'))

  model.add(Convolution2D(64, (3, 3), activation='elu'))

  model.add(Convolution2D(64, (3, 3), activation='elu'))

  model.add(Flatten())

  # Fully connected layers with L2 regularization and dropout
  model.add(Dense(100, activation = 'elu'))

  model.add(Dense(50, activation = 'elu'))

  model.add(Dense(10, activation = 'elu'))


  model.add(Dense(1))
  adam = Adam(learning_rate=1e-4)

  optimizer = adam
  model.compile(loss='mse', optimizer=optimizer)
  return model