import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf')+glob.glob('/usr/share/fonts/**/texgyretermes-*.otf',recursive=True): fm.fontManager.addfont(f)
_names={f.name for f in fm.fontManager.ttflist}
_font=next((n for n in ['TeX Gyre Termes','Times New Roman','Nimbus Roman','Liberation Serif'] if n in _names),'serif')
plt.rcParams.update({'font.family':_font,'mathtext.fontset':'stix','pdf.fonttype':42,'font.size':7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','xtick.color':'#555555','ytick.color':'#555555','axes.linewidth':0.6})
import os
HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,'..','paper_results')+os.sep
OUT=os.path.join(HERE,'out')+os.sep
os.makedirs(OUT,exist_ok=True)
