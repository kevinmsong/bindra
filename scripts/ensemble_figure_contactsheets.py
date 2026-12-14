"""Internal figure review sheets; manuscript exports remain separate artifacts."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from bindra.manuscript.artifacts import write_json,sha256
import pymupdf


def main():
    root=Path('runs/manuscript/20261017/ensemble-case-studies')
    paths=sorted((root/'structures').glob('*/*.pdf'))
    paths+=sorted((root/'figures').glob('*.pdf'))
    paths+=sorted((root/'fishing').glob('*/*.pdf'))
    out=Path('output/qa/ensemble');out.mkdir(parents=True,exist_ok=True)
    renders=out/'pdf-renders';renders.mkdir(exist_ok=True)
    sheets=[]
    for start in range(0,len(paths),6):
        selection=paths[start:start+6];canvas=Image.new('RGB',(1600,1590),'#e5e5e5')
        draw=ImageDraw.Draw(canvas)
        for index,path in enumerate(selection):
            with pymupdf.open(path) as document:
                if len(document)!=1:raise ValueError(f'Expected single-page scientific figure: {path}')
                pixels=document[0].get_pixmap(dpi=150,alpha=False)
                source=Image.frombytes('RGB',[pixels.width,pixels.height],pixels.samples)
            render=renders/f'{path.parent.name}--{path.stem}.png';source.save(render)
            source.thumbnail((790,490))
            column,row=index%2,index//2;left=column*800+(800-source.width)//2;top=row*530+30
            canvas.paste(source,(left,top))
            draw.text((column*800+8,row*530+7),str(path.parent.name)+' / '+path.stem,fill='black')
        path=out/f'figures-{start//6+1:02}.png';canvas.save(path)
        sheets.append({'sheet':str(path),'sheet_sha256':sha256(path),'rendering':'MuPDF PDF rasterization at 150 dpi; thumbnails for overview',
            'figures':[{'render':str(renders/f'{p.parent.name}--{p.stem}.png'),'pdf':str(p.resolve()),
            'sha256':sha256(p)} for p in selection]})
    write_json(out/'sheets.json',sheets)
    print(f'{len(paths)} figures in {len(sheets)} review sheets')


if __name__=='__main__':main()
