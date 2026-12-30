from pathlib import Path
import sys,numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'outputs/src'))
from joint_grid import load,torch,OFFICIAL,OUT
from PIL import Image
a=np.load(OUT/'joint_10000.npy')
i=int(a[:,0].argsort()[4999])
x=torch.tensor(np.load(OFFICIAL/'data/mnist_test_seq.npy',mmap_mode='r')[:,i].copy(),device='cuda')[None,:,None]/255.
m=load()
y=m.run(x[:,:10].contiguous(),check=True)
err=(y-x[:,10:]).square().sum((2,3,4))[0]
print(i,a[i],err,err.mean())
np.testing.assert_allclose(err.mean().item(),a[i,0],atol=.002)
out=Image.new('RGB',(676,268),'white')
for j in range(10):
 for k,u in enumerate([x[0,j,0],x[0,j+10,0],y[0,j,0]]):
  out.paste(Image.fromarray((u.clamp(0,1)*255).byte().cpu().numpy()),(68*j,68*k))
 mask=np.zeros(16,dtype='uint8')
 mask[m.ws[j][0].cpu().numpy()]=1
 print(j+11,np.where(mask==0)[0]+1)
 for n,on in enumerate(mask):
  l=68*j+16*(n%4);t=204+16*(n//4)
  out.paste('#145a69' if on else '#e1e6e9',(l,t,l+15,t+15))
out.save('example.png')
