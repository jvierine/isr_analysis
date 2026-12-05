! Batch IRI2020 vertical profiles at one location.
! Input lines:  Y M D UT_hours latitude longitude z_begin z_end z_step
! Output lines: altitude_km Ne_m3 H+ He+ O+ N+ fractions Ti_K Te_K (one per height)
! Settings match iri_compare_driver.f90: TBT2015 topside composition, fractions
! of total ion density (JF22), storm-time foF2 option left at its default (on).
program iri_profile
implicit none
logical jf(50)
integer y,m,d,ios,i,n
real ut,lat,lon,z0,z1,dz,oarr(100),outf(20,1000)
call read_ig_rz
call readapf107
jf=.true.
jf(4:6)=.false.
jf(12)=.false.
jf(22)=.true.
jf(23)=.false.
jf(28:30)=.false.
jf(33:35)=.false.
do
 read(*,*,iostat=ios) y,m,d,ut,lat,lon,z0,z1,dz
 if(ios/=0) exit
 oarr=0.
 outf=0.
 call IRI_SUB(jf,0,lat,lon,y,m*100+d,ut+25.,z0,z1,dz,outf,oarr)
 n=nint((z1-z0)/dz)+1
 do i=1,n
  write(*,'(9ES16.7)') z0+(i-1)*dz,outf(1,i),outf(6,i)/100.,outf(7,i)/100., &
       outf(5,i)/100.,outf(11,i)/100.,outf(3,i),outf(4,i)
 enddo
enddo
end program
