# On PYTHONPATH of a server started by `tilekv serve`: attaches TileKV in every Python process of the server.
import tilekv.hooks

tilekv.hooks.install()
