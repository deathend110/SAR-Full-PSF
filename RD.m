function SAR_image=RD(echo,fc,tnrn,gama,R0,c,Fs,Tp,lambda,fnrn,fnan,v,tnan,Ta,PRF)
% RC
[nrn,nan]=size(echo);
x=(echo);%.*(exp(-1i*2*pi*fc*tnrn).*ones(1,nan));
Hr=zeros(nrn,nan);
Hrr=exp(1i*pi*gama*(tnrn(-fix(Tp*Fs)/2+nrn/2+1:fix(Tp*Fs)/2+nrn/2)-2*R0/c).^2)*ones(1,nan);
Hr(-fix(Tp*Fs)/2+nrn/2+1:fix(Tp*Fs)/2+nrn/2,:)=Hrr;
Comp_fr_ta=fftshift(fft(fftshift(x,1),[],1),1).*conj(fftshift(fft(fftshift(Hr,1),[],1),1));
Range_Com_tr_ta=fftshift(ifft(fftshift(Comp_fr_ta,1),[],1),1);

% RCMC
Range_Com_fr_ta=fftshift(fft(fftshift(Range_Com_tr_ta,1),[],1),1);
TD=fftshift(fft(fftshift(Range_Com_fr_ta,2),[],2),2);
RC=lambda^2*(R0).*(ones(nrn,1)*fnan.').^2/8/v/v;
HR=exp(1i*2*pi*(fnrn*ones(1,nan))*2.*RC/c);
TD_RC=TD.*HR;
TD_fr_ta=fftshift(ifft(fftshift(TD_RC,2),[],2),2);
echo_RCMC_tr_ta=fftshift(ifft(fftshift(TD_fr_ta,1),[],1),1);

% SARimage
deltaR=c/2/Fs;
Rscal=((-nrn/2:nrn/2-1).'*deltaR);
kar=-2*v*v./lambda./(Rscal+R0); %% 

Ha=zeros(nrn,nan);
Haa=exp(-1i*pi*kar*(tnan(-fix(Ta*PRF)/2+nan/2+1:fix(Ta*PRF)/2+nan/2)).^2);
Ha(:,-fix(Ta*PRF)/2+nan/2+1:fix(Ta*PRF)/2+nan/2)=Haa;
RD_tr_fa=fftshift(fft(fftshift(echo_RCMC_tr_ta,2),[],2),2).*(fftshift(fft(fftshift(Ha,2),[],2),2));
SAR_image=fftshift(ifft(fftshift(RD_tr_fa,2),[],2),2);