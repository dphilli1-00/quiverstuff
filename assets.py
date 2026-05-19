from flask_assets import Bundle, Environment
from .. import app

bundles = {
    'serenity_css': Bundle(
        'css/serenity.css',
        'css/lib/dygraph.css'),

    'serenity_js': Bundle(
        'javascript/serenity.js',
        'javascript/lib/dygraph.js',
        'javascript/lib/shapes.js',
        'javascript/lib/synchronizer.js',
        'javascript/lib/plotly-latest.min.js',
        )
    }

assets = Environment(app)
assets.register(bundles)
