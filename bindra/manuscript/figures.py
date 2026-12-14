"""Scientific plotting defaults and source-linked 600 dpi/vector exports."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bindra.manuscript.artifacts import write_json, sha256

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]

def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white"})


def text_geometry(fig):
    """Check displayed text boxes after final layout; data marks are not text."""
    from matplotlib.text import Text
    fig.canvas.draw();renderer=fig.canvas.get_renderer();records=[];overlaps=[];hidden=set()
    # Matplotlib allocates tick Text objects beyond view limits but does not
    # draw them. Their visible flag alone is insufficient for geometry QA.
    for axes in fig.axes:
        for axis in (axes.xaxis,axes.yaxis):
            low,high=sorted(axis.get_view_interval());tolerance=max(1.,abs(high-low))*1e-10
            for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                if not axes.axison or not low-tolerance<=tick.get_loc()<=high+tolerance:
                    hidden.update((id(tick.label1),id(tick.label2)))
    for item in fig.findobj(match=Text):
        if id(item) in hidden or not item.get_visible() or not item.get_text().strip():continue
        box=item.get_window_extent(renderer)
        if box.width<=0 or box.height<=0:continue
        records.append((item.get_text(),box))
    for index,(left,a) in enumerate(records):
        for right,b in records[index+1:]:
            width=min(a.x1,b.x1)-max(a.x0,b.x0)
            height=min(a.y1,b.y1)-max(a.y0,b.y0)
            if width>2 and height>2 and width*height/min(a.width*a.height,b.width*b.height)>.08:
                overlaps.append({'left':left,'right':right})
    return {'text_count':len(records),'overlapping_text':overlaps}

def inspect_exports(stem, *, expected_dpi=600):
    """Mechanical raster, embedded-font and PDF-boundary QA; visual QA is separate."""
    import pymupdf
    from PIL import Image
    stem=Path(stem);errors=[];rasters={}
    for extension in ('png','tiff'):
        with Image.open(stem.with_suffix('.'+extension)) as raster:
            dpi=tuple(float(v) for v in raster.info.get('dpi',(0,0)))
            rasters[extension]={'pixels':list(raster.size),'dpi':list(dpi),'mode':raster.mode}
            if len(dpi)!=2 or any(abs(v-expected_dpi)>.1 for v in dpi):errors.append(extension+' DPI metadata mismatch')
    if rasters['png']['pixels']!=rasters['tiff']['pixels']:errors.append('PNG/TIFF size mismatch')
    with pymupdf.open(stem.with_suffix('.pdf')) as document:
        fonts=[];sizes=[];body_sizes=[];outside=[];images=0;page_count=len(document)
        for page in document:
            images+=len(page.get_images())
            for font in page.get_fonts(full=True):
                xref,extension,kind,name,*_=font
                embedded=bool(document.extract_font(xref)[3]) if xref else False
                fonts.append({'name':name,'type':kind,'embedded':embedded})
                if not embedded:errors.append('PDF font not embedded: '+name)
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        sizes.append(span['size']);rect=pymupdf.Rect(span['bbox'])
                        # Superscripts (e.g. log tick exponents) are deliberately
                        # smaller than body text; report both rather than hiding them.
                        if not span.get('flags',0)&1:body_sizes.append(span['size'])
                        if not (page.rect+pymupdf.Rect(-.5,-.5,.5,.5)).contains(rect):outside.append(span['text'])
        page=document[0];page_points=[page.rect.width,page.rect.height]
        expected_pixels=[round(v/72*expected_dpi) for v in page_points]
        if any(abs(a-b)>2 for a,b in zip(expected_pixels,rasters['png']['pixels'])):errors.append('PDF/raster physical size mismatch')
    if outside:errors.append('PDF text outside page')
    if errors:raise ValueError('; '.join(errors))
    return {'automatic_checks':'passed','raster_dpi':expected_dpi,'rasters':rasters,'pdf_pages':page_count,
        'pdf_page_points':page_points,'pdf_fonts':fonts,'minimum_font_points':min(sizes) if sizes else None,
        'minimum_body_font_points':min(body_sizes) if body_sizes else None,
        'pdf_embedded_images':images,'clipped_text':outside,'visual_review_status':'pending'}


def save(fig, stem, sources, caption):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'BINDRA-scientific-figures-v1'})
    # Freeze a single physical geometry before changing export backends/DPI.
    # Re-running constrained_layout for every format can move colorbars and
    # produce different PNG/TIFF dimensions despite identical nominal DPI.
    fig.canvas.draw()
    geometry=text_geometry(fig)
    if geometry['overlapping_text']:
        raise ValueError('overlapping figure text: '+str(geometry['overlapping_text']))
    bounds=fig.get_tightbbox(fig.canvas.get_renderer()).padded(.06).frozen()
    fig.set_layout_engine('none')
    for ext in ("pdf", "svg", "png", "tiff"):
        # A report refresh must not invalidate review solely through timestamps
        # or randomized SVG element identifiers.
        metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else None
        fig.savefig(stem.with_suffix("."+ext), dpi=600, bbox_inches=bounds,metadata=metadata)
    qa=inspect_exports(stem)
    write_json(stem.with_suffix(".sources.json"), {"caption": caption, "dpi": 600,
        "visual_review_status":"pending","pdf_sha256":sha256(stem.with_suffix(".pdf")),
        "export_qa":{**qa,**geometry},
        "artifacts":{extension:sha256(stem.with_suffix('.'+extension)) for extension in ('pdf','svg','png','tiff')},
        "sources": [{"path": str(p), "sha256": sha256(p)} for p in sources]})
    plt.close(fig)
    render_pdf(stem.with_suffix(".pdf"))

def render_pdf(path):
    import pymupdf
    path = Path(path)
    with pymupdf.open(path) as document:
        page = document[0]
        output = path.with_suffix(".preview.png")
        page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(output)
    return output
