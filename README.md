# neutronpy

It is my personal fork of the original neutronpy project.
I bumped it to v2.0.0 after doing several fixes.
I have included resolution calcualtion options from Tobi Weber, and heavily reworked the resolution convolution functions.

The package is not well tested, I used it for some internal tests and it worked very well.
It is an interim package for me, forked from [neutronpy](https://github.com/neutronpy/neutronpy) and on its way to be developed into [qespace_instrument](https://github.com/qespace/qespace_instrument).

The installation method move to `uv`. The dependencies have incompatible versions, especially because of numpy and matplotlib.

Also the package is bit inflated for future developments. I have removed everything I don't use at the moment.

# TODO

 - [x] Cleanups
 - [x] check versions and packages. lmfit (and matplotlib?) has problem with new numpy
   - [x] ~~add brille~~ do not do it