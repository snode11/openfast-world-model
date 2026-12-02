! SPDX-License-Identifier: Apache-2.0
module FAST_Farm_WorldModel_IO
   use FAST_Farm_WorldModel
   use iso_fortran_env, only: iostat_end, error_unit
   use ieee_arithmetic
   implicit none
   private
   public :: world_model_cli
   integer, parameter :: line_size = 262144
   type Table
      character(48), allocatable :: name(:)
      real(wp), allocatable :: data(:,:)
   end type
contains
   subroutine fail(message)
      character(*), intent(in) :: message
      write(error_unit,'(a)') 'FAST.Farm world model: '//trim(message)
      error stop 2
   end subroutine

   function arg(index) result(s)
      integer, intent(in) :: index
      character(:), allocatable :: s
      integer :: n, status
      call get_command_argument(index, length=n, status=status)
      if (status/=0 .or. n==0) call fail('missing command argument')
      allocate(character(n)::s)
      call get_command_argument(index,s,status=status)
      if (status/=0) call fail('invalid command argument')
   end function

   logical function valid_name(s)
      character(*), intent(in) :: s
      character(*), parameter :: letters='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
      valid_name = len_trim(s)>0
      if (valid_name) valid_name = index(letters,s(1:1))>0 .and. verify(trim(s),letters//'0123456789_')==0
   end function

   integer function fields(line,names)
      character(*), intent(in) :: line
      character(48), optional, intent(out) :: names(:)
      integer :: i, first, n
      logical :: white
      fields=0
      first=0
      n=len_trim(line)
      do i=1,n+1
         white=.true.
         if (i<=n) white=iachar(line(i:i))<=32
         if (.not.white .and. first==0) first=i
         if (white .and. first>0) then
            fields=fields+1
            if (present(names)) then
               if (fields>size(names) .or. i-first>len(names)) call fail('invalid column name')
               names(fields)=line(first:i-1)
            end if
            first=0
         endif
      end do
   end function

   subroutine record(unit,line)
      integer, intent(in) :: unit
      character(*), intent(out) :: line
      integer :: ios
      read(unit,'(a)',iostat=ios) line
      if (ios/=0) call fail('incomplete input record')
      if (len_trim(line)==len(line)) call fail('input record too long')
   end subroutine

   real(wp) function number(s)
      character(*), intent(in) :: s
      integer :: ios
      if (len_trim(s)==0 .or. verify(trim(s),'0123456789.EeDd+-')/=0) call fail('invalid numeric argument')
      read(s,*,iostat=ios) number
      if (ios/=0) call fail('invalid number: '//s)
      if (.not.ieee_is_finite(number)) call fail('nonfinite number: '//s)
   end function

   subroutine numbers(line,v,missing)
      character(*), intent(in) :: line
      real(wp), intent(out) :: v(:)
      logical, intent(in) :: missing
      integer :: ios
      character(*), parameter :: numeric='0123456789.EeDd+- '//achar(9)//achar(13)
      if (fields(line)/=size(v)) call fail('unexpected number of numeric fields')
      if (verify(trim(line),numeric//'NaAn')/=0) call fail('invalid numeric record')
      read(line,*,iostat=ios) v
      if (ios/=0) call fail('invalid numeric record')
      if (missing) then
         if (any(.not.ieee_is_finite(v) .and. .not.ieee_is_nan(v))) call fail('infinite observation')
      else
         if (.not.all(ieee_is_finite(v))) call fail('nonfinite input')
      endif
   end subroutine

   subroutine vector(unit,v)
      integer, intent(in) :: unit
      real(wp), intent(out) :: v(:)
      character(line_size) :: line
      call record(unit,line)
      call numbers(line,v,.false.)
   end subroutine

   subroutine open_read(path,unit)
      character(*), intent(in) :: path
      integer, intent(out) :: unit
      integer :: ios
      open(newunit=unit,file=path,status='old',action='read',iostat=ios)
      if (ios/=0) call fail('cannot open '//path)
   end subroutine

   subroutine open_new(path,unit)
      character(*), intent(in) :: path
      integer, intent(out) :: unit
      integer :: ios
      open(newunit=unit,file=path,status='new',action='write',iostat=ios)
      if (ios/=0) call fail('output exists or cannot be created: '//path)
   end subroutine

   subroutine finish_file(unit)
      integer, intent(in) :: unit
      integer :: ios
      character(1) :: extra
      read(unit,'(a)',iostat=ios) extra
      if (ios/=iostat_end) call fail('unexpected record at end of file')
      close(unit)
   end subroutine

   subroutine load_model(path,m)
      character(*), intent(in) :: path
      type(ModalModel), intent(out) :: m
      character(line_size) :: line
      character(48) :: parts(3)
      integer :: unit, k, n
      real(wp) :: row(3)
      call open_read(path,unit)
      call record(unit,line)
      if (trim(line)/='FASTFARM_MODAL_2') call fail('unsupported model format')
      call vector(unit,row)
      if (any(row<0) .or. any(row>[64,20,256])) call fail('model dimensions out of range')
      if (any(row/=aint(row)) .or. any(row(:2)<1)) call fail('invalid model dimensions')
      m%nm=int(row(1)); m%nu=int(row(2)); m%ny=int(row(3))
      m%nf=1+2*m%nu; m%nb=m%nf*(1+2*m%nm)
      call vector(unit,row)
      m%dt=row(1); m%hmin=row(2); m%hmax=row(3)
      if (m%dt<=0 .or. m%hmin<=-1 .or. m%hmin>=m%hmax) call fail('invalid dt or stiffness range')
      allocate(m%frequency(m%nm),m%damping(m%nm),m%participation(m%nm))
      allocate(m%input_name(m%nu),m%center(m%nu),m%scale(m%nu))
      allocate(m%output_name(m%ny),m%output_scale(m%ny),m%w(m%ny,m%nb),m%wd(m%ny,m%nb),m%wh(m%ny,m%nb))
      do k=1,m%nu
         call record(unit,line)
         n=fields(line,parts)
         if (n/=3) call fail('invalid input metadata')
         m%input_name(k)=parts(1); m%center(k)=number(trim(parts(2))); m%scale(k)=number(trim(parts(3)))
         if (.not.valid_name(parts(1)) .or. parts(1)=='Time' .or. m%scale(k)<=0) call fail('invalid input channel')
         if (any(m%input_name(:k-1)==parts(1))) call fail('duplicate input name')
      end do
      do k=1,m%ny
         call record(unit,line)
         n=fields(line,parts)
         if (n/=2) call fail('invalid output metadata')
         m%output_name(k)=parts(1); m%output_scale(k)=number(trim(parts(2)))
         if (.not.valid_name(parts(1)) .or. parts(1)=='Time' .or. m%output_scale(k)<=0) call fail('invalid output channel')
         if (any(m%output_name(:k-1)==parts(1))) call fail('duplicate output name')
      end do
      do k=1,m%nm
         call vector(unit,row)
         if (row(1)<=0 .or. row(1)*m%dt>=0.5_wp .or. row(2)<=0 .or. row(3)<0 .or. row(3)>1) &
            call fail('invalid modal frequency, damping or participation')
         m%frequency(k)=row(1); m%damping(k)=row(2); m%participation(k)=row(3)
      end do
      do k=1,m%ny
         call vector(unit,m%w(k,:))
         call vector(unit,m%wd(k,:))
         call vector(unit,m%wh(k,:))
      end do
      call finish_file(unit)
   end subroutine

   subroutine load_table(path,missing,t)
      character(*), intent(in) :: path
      logical, intent(in) :: missing
      type(Table), intent(out) :: t
      character(line_size) :: line
      integer :: u,n,k,cols,ios
      call open_read(path,u)
      call record(u,line)
      cols=fields(line)
      if (cols<2 .or. cols>257) call fail('invalid table column count')
      allocate(t%name(cols))
      k=fields(line,t%name)
      if (t%name(1)/='Time') call fail('first table column must be Time')
      do k=1,cols
         if (.not.valid_name(t%name(k)) .or. any(t%name(:k-1)==t%name(k))) call fail('invalid or duplicate column')
      end do
      n=0
      do
         read(u,'(a)',iostat=ios) line
         if (ios==iostat_end) exit
         if (ios/=0 .or. len_trim(line)==len(line)) call fail('cannot read table')
         n=n+1
      end do
      if (n<1) call fail('empty time series')
      rewind(u); call record(u,line)
      allocate(t%data(cols,n))
      do k=1,n
         call record(u,line)
         call numbers(line,t%data(:,k),missing)
      end do
      close(u)
      if (.not.all(ieee_is_finite(t%data(1,:)))) call fail('nonfinite time')
   end subroutine

   subroutine drivers(m,t)
      type(ModalModel), intent(in) :: m
      type(Table), intent(in) :: t
      integer :: n
      if (size(t%name)/=m%nu+1) call fail('unexpected driver count')
      if (any(t%name(2:)/=m%input_name)) call fail('driver names/order differ from model')
      n=size(t%data,2)
      if (any(abs(t%data(1,2:n)-t%data(1,1:n-1)-m%dt)>1.e-6_wp*m%dt)) call fail('time step differs from model')
   end subroutine

   subroutine same_times(t,u,dt)
      type(Table), intent(in) :: t,u
      real(wp), intent(in) :: dt
      if (size(t%data,2)/=size(u%data,2)) call fail('different time series lengths')
      if (any(abs(t%data(1,:)-u%data(1,:))>dt*1.e-6_wp)) call fail('different time stamps')
   end subroutine

   subroutine load_state(path,m,x)
      character(*), intent(in) :: path
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(inout) :: x(2)
      integer :: u,k,b
      real(wp) :: dims(2)
      character(100) :: header
      call open_read(path,u)
      call record(u,header)
      if (header/='FASTFARM_MODAL_STATE_2') call fail('invalid initial state')
      call vector(u,dims)
      if (any(dims/=[m%nf,m%nm])) call fail('state dimensions differ from model')
      do b=1,2
         do k=1,m%nm
            call vector(u,x(b)%q(:,k))
            call vector(u,x(b)%v(:,k))
         end do
      end do
      call finish_file(u)
   end subroutine

   subroutine save_state(path,m,x)
      character(*), intent(in) :: path
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(in) :: x(2)
      integer :: u
      call open_new(path,u)
      call state_records(u,m,x)
      close(u)
   end subroutine

   subroutine state_records(u,m,x)
      integer, intent(in) :: u
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(in) :: x(2)
      integer :: k,b
      write(u,'(a)') 'FASTFARM_MODAL_STATE_2'
      write(u,'(2(i0,1x))') m%nf,m%nm
      do b=1,2
         do k=1,m%nm
            write(u,'(*(es24.16e3,1x))') x(b)%q(:,k)
            write(u,'(*(es24.16e3,1x))') x(b)%v(:,k)
         end do
      end do
   end subroutine

   subroutine simulate(m,h,dh,u,du,x0,dx0,features,y,dy,last)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h,dh
      type(Table), intent(in) :: u,du
      type(ModeState), intent(in) :: x0(2),dx0(2)
      logical, intent(in) :: features
      real(wp), allocatable, intent(out) :: y(:,:),dy(:,:)
      type(ModeState), intent(out) :: last(2)
      type(ModeState) :: dx(2)
      real(wp) :: f(m%nf),df(m%nf),prev(m%nf),dprev(m%nf),phi(m%nb),dphi(m%nb),base(m%nb),dbase(m%nb)
      integer :: i,n,cols
      last=x0; dx=dx0
      n=size(u%data,2); cols=merge(3*m%nb,m%ny,features)
      allocate(y(cols,n),dy(cols,n))
      do i=1,n
         call input_features(m,u%data(2:,i),du%data(2:,i),f,df)
         if (i>1) then
            call advance(m,0._wp,0._wp,(prev+f)/2,(dprev+df)/2,last(1),dx(1))
            call advance(m,h,dh,(prev+f)/2,(dprev+df)/2,last(2),dx(2))
         endif
         call basis(m,last(1),f,base)
         call basis(m,dx(1),df,dbase)
         call basis(m,last(2),f,phi)
         call basis(m,dx(2),df,dphi)
         if (features) then
            y(:,i)=[base,phi-base,h*phi]; dy(:,i)=[dbase,dphi-dbase,dh*phi+h*dphi]
         else
            call observe(m,h,dh,base,dbase,phi,dphi,y(:,i),dy(:,i))
         endif
         prev=f; dprev=df
      end do
      if (.not.all(ieee_is_finite(y)) .or. .not.all(ieee_is_finite(dy))) call fail('nonfinite prediction or tangent')
   end subroutine

   subroutine write_series(path,m,t,y,dy,features)
      character(*), intent(in) :: path
      type(ModalModel), intent(in) :: m
      type(Table), intent(in) :: t
      real(wp), intent(in) :: y(:,:),dy(:,:)
      logical, intent(in) :: features
      integer :: i,u
      call open_new(path,u)
      write(u,'(a)',advance='no') 'Time'
      if (features) then
         do i=1,size(y,1)
            write(u,'(1x,a,i0)',advance='no') 'f',i
         end do
      else
         do i=1,m%ny
            write(u,'(1x,a)',advance='no') trim(m%output_name(i))
         end do
         do i=1,m%ny
            write(u,'(1x,a)',advance='no') 'd_'//trim(m%output_name(i))
         end do
      endif
      write(u,'()')
      do i=1,size(y,2)
         if (features) then
            write(u,'(*(es24.16e3,1x))') t%data(1,i),y(:,i)
         else
            write(u,'(*(es24.16e3,1x))') t%data(1,i),y(:,i),dy(:,i)
         endif
      end do
      close(u)
   end subroutine

   subroutine channel_indices(m,t,ids)
      type(ModalModel), intent(in) :: m
      type(Table), intent(in) :: t
      integer, intent(out) :: ids(:)
      integer :: j,k
      do j=1,size(ids)
         ids(j)=0
         do k=1,m%ny
            if (t%name(j+1)==m%output_name(k)) ids(j)=k
         end do
         if (ids(j)==0) call fail('unknown output channel: '//trim(t%name(j+1)))
      end do
   end subroutine

   subroutine adjoint(m,h,u,du,x0,dx0,cot,path)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(Table), intent(in) :: u,du,cot
      type(ModeState), intent(in) :: x0(2),dx0(2)
      character(*), intent(in) :: path
      type(ModeState) :: last(2), adj(2)
      real(wp), allocatable :: pred(:,:),sens(:,:),gu(:,:)
      real(wp) :: seed(m%ny),b0(m%nb),bh(m%nb),mat(m%nb),carry(m%nf),bar(m%nf),mid(m%nf),scaled(m%nu),gh
      integer :: ids(size(cot%name)-1),i,j,n,out
      call same_times(u,cot,m%dt)
      call channel_indices(m,cot,ids)
      ! One forward stiffness direction and one reverse state/input sweep cover the complete loss.
      call simulate(m,h,1._wp,u,du,x0,dx0,.false.,pred,sens,last)
      n=size(u%data,2)
      allocate(gu(m%nu,n))
      do j=1,2
         call initialize_state(m,adj(j))
      end do
      gh=0; carry=0
      do i=n,1,-1
         seed=0
         seed(ids)=cot%data(2:,i)
         gh=gh+dot_product(seed,sens(:,i))
         mat=matmul(seed,m%wd)
         b0=matmul(seed,m%w)-mat
         bh=mat+h*matmul(seed,m%wh)
         bar=carry
         call add_basis_adjoint(m,b0,adj(1),bar)
         call add_basis_adjoint(m,bh,adj(2),bar)
         if (i>1) then
            mid=0
            call reverse_step(m,0._wp,adj(1),mid)
            call reverse_step(m,h,adj(2),mid)
            carry=mid/2
            bar=bar+carry
         endif
         scaled=(u%data(2:,i)-m%center)/m%scale
         gu(:,i)=(bar(2:1+m%nu)+bar(2+m%nu:)*(1-tanh(scaled)**2))/m%scale
      end do
      if (.not.ieee_is_finite(gh) .or. .not.all(ieee_is_finite(gu))) call fail('nonfinite adjoint')
      do j=1,2
         if (.not.all(ieee_is_finite(adj(j)%q)) .or. .not.all(ieee_is_finite(adj(j)%v))) call fail('nonfinite state adjoint')
      end do
      call open_new(path,out)
      write(out,'(a)') 'FASTFARM_MODAL_ADJOINT_1'
      write(out,'(a,1x,es24.16e3)') 'd_stiffness',gh
      write(out,'(i0)') n
      write(out,'(a)',advance='no') 'Time'
      do j=1,m%nu
         write(out,'(1x,a)',advance='no') trim(m%input_name(j))
      end do
      write(out,'()')
      do i=1,n
         write(out,'(*(es24.16e3,1x))') u%data(1,i),gu(:,i)
      end do
      call state_records(out,m,adj)
      close(out)
   end subroutine

   subroutine estimate(m,h,u,du,x0,dx0,obs,relative,path)
      type(ModalModel), intent(in) :: m
      real(wp), intent(inout) :: h
      type(Table), intent(in) :: u,du,obs
      type(ModeState), intent(in) :: x0(2),dx0(2)
      logical, intent(in) :: relative
      character(*), intent(in) :: path
      type(ModeState) :: last(2)
      real(wp), allocatable :: ref(:,:), tmp(:,:), pred(:,:), sens(:,:)
      integer :: ids(size(obs%name)-1),nobs,iteration,trial,out
      real(wp) :: loss,gradient,curvature,initial,proposal,candidate,closs,cgrad,ccurv,tol
      logical :: converged
      call same_times(u,obs,m%dt)
      call channel_indices(m,obs,ids)
      nobs=count(ieee_is_finite(obs%data(2:,:)))
      if (nobs==0) call fail('no finite observations')
      if (relative) then
         if (m%hmin>0 .or. m%hmax<0) call fail('healthy reference outside model range')
         call simulate(m,0._wp,0._wp,u,du,x0,dx0,.false.,ref,tmp,last)
      endif
      call objective(h,loss,gradient,curvature)
      initial=loss
      converged=.false.
      do iteration=1,40
         if (curvature<=1.e-20_wp) call fail('stiffness is unobservable on the supplied channels')
         proposal=max(m%hmin,min(m%hmax,h-gradient/curvature))
         tol=1.e-9_wp*(1+abs(h))
         if (abs(proposal-h)<=tol) then
            converged=.true.
            exit
         endif
         do trial=0,23
            candidate=h+(proposal-h)*0.5_wp**trial
            call objective(candidate,closs,cgrad,ccurv)
            if (closs<=loss) exit
         end do
         if (trial>23) exit
         h=candidate; loss=closs; gradient=cgrad; curvature=ccurv
      end do
      if (.not.converged) call fail('stiffness inversion did not converge')
      call open_new(path,out)
      write(out,'(a)') 'stiffness initial_loss final_loss rms_sensitivity observations at_bound'
      write(out,'(4(es24.16e3,1x),i0,1x,i0)') h,initial,loss,sqrt(curvature),nobs, &
         merge(1,0,h==m%hmin .or. h==m%hmax)
      close(out)
   contains
      subroutine objective(health,value,grad,curv)
         real(wp), intent(in) :: health
         real(wp), intent(out) :: value,grad,curv
         real(wp) :: residual,slope
         integer :: i,j,k
         call simulate(m,health,1._wp,u,du,x0,dx0,.false.,pred,sens,last)
         value=0; grad=0; curv=0
         do i=1,size(pred,2)
            do j=1,size(ids)
               if (ieee_is_nan(obs%data(j+1,i))) cycle
               k=ids(j)
               residual=pred(k,i)-obs%data(j+1,i)
               if (relative) residual=residual-ref(k,i)
               residual=residual/m%output_scale(k)
               slope=sens(k,i)/m%output_scale(k)
               value=value+residual**2
               grad=grad+residual*slope
               curv=curv+slope**2
            end do
         end do
         value=value/nobs; grad=grad/nobs; curv=curv/nobs
         if (.not.all(ieee_is_finite([value,grad,curv]))) call fail('nonfinite inverse objective')
      end subroutine
   end subroutine

   subroutine world_model_cli()
      type(ModalModel) :: m
      type(ModeState) :: x0(2),dx0(2),last(2)
      type(Table) :: u,du,obs
      character(:), allocatable :: mode,outfile
      real(wp) :: h,dh
      real(wp), allocatable :: y(:,:),dy(:,:)
      integer :: n,required,b
      n=command_argument_count()
      if (n<2) call fail('use --world-model help for usage')
      mode=arg(2)
      if (mode=='help' .or. mode=='-h' .or. mode=='--help') then
         write(*,'(a)') 'FAST.Farm --world-model MODE MODEL H DRIVERS OUTPUT [arguments]'
         write(*,'(a)') '  rollout | basis | state    [INITIAL_STATE]'
         write(*,'(a)') '  tangent                   DH DRIVER_DIRECTIONS [INITIAL_STATE [STATE_DIRECTION]]'
         write(*,'(a)') '  adjoint                   OUTPUT_COTANGENTS [INITIAL_STATE]'
         write(*,'(a)') '  infer | infer-delta       OBSERVATIONS [INITIAL_STATE]'
         return
      endif
      select case(mode)
      case('basis','rollout','state')
         required=6
      case('infer','infer-delta','adjoint')
         required=7
      case('tangent')
         required=8
      case default
         call fail('unknown mode: '//mode)
      end select
      if (n<required .or. n>required+merge(2,1,mode=='tangent')) call fail('wrong argument count; see --world-model help')
      call load_model(arg(3),m)
      if (mode/='basis' .and. m%ny==0) call fail('model has no calibrated output channels')
      h=number(arg(4))
      if (h<m%hmin .or. h>m%hmax) call fail('stiffness outside calibrated range')
      call load_table(arg(5),.false.,u)
      call drivers(m,u)
      outfile=arg(6)
      dh=1
      if (mode=='tangent') then
         dh=number(arg(7))
         call load_table(arg(8),.false.,du)
         call drivers(m,du)
         call same_times(u,du,m%dt)
      else
         du=u
         du%data(2:,:)=0
      endif
      do b=1,2
         call initialize_state(m,x0(b))
         call initialize_state(m,dx0(b))
      end do
      if (n>=required+1) call load_state(arg(required+1),m,x0)
      if (n>=required+2) call load_state(arg(required+2),m,dx0)
      if (mode=='adjoint') then
         call load_table(arg(7),.false.,obs)
         call adjoint(m,h,u,du,x0,dx0,obs,outfile)
         return
      endif
      if (mode=='infer' .or. mode=='infer-delta') then
         call load_table(arg(7),.true.,obs)
         call estimate(m,h,u,du,x0,dx0,obs,mode=='infer-delta',outfile)
         return
      endif
      call simulate(m,h,dh,u,du,x0,dx0,mode=='basis',y,dy,last)
      if (mode=='state') then
         call save_state(outfile,m,last)
      else
         call write_series(outfile,m,u,y,dy,mode=='basis')
      endif
   end subroutine
end module
